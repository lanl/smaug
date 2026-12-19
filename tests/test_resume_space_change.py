"""Unit tests for resume-time space changes in ``AsyncSimOptAgent``.

Covers ``merge_run_specs``, the ``_SpaceCodec`` encode/decode paths (including the
``SpaceChangePolicy`` aware encoder), the validation branches of ``resume_run``,
``_resubmit_cancelled_trial`` and failure handling in ``_collect_completions``.
No orchestration loop is run: ``_orchestrate_run`` is replaced by a stub and the
owning simulation agent is a small in-memory fake.
"""

import asyncio
import json
import logging
import threading
from pathlib import Path

import pytest

from smaug.agents.async_simagent import JobInfo, JobStatus
from smaug.agents.async_simoptagent import (
    AsyncSimOptAgent,
    OptimizationRun,
    SpaceChangePolicy,
    TrialRecord,
    _SpaceCodec,
)

SPACE = {
    "x": {"type": "real", "low": 0.0, "high": 10.0},
    "n": {"type": "int", "low": 2, "high": 6},
    "c": {"type": "cat", "choices": ["a", "b", "c"]},
}


def _codec(space: dict[str, object] | None = None) -> _SpaceCodec:
    """Build a codec from a space mapping (defaults to ``SPACE``).

    Args:
        space: Optional space mapping.

    Returns:
        The parsed codec.
    """
    return _SpaceCodec.from_space_json(json.dumps(space or SPACE))


def _bare_agent() -> AsyncSimOptAgent:
    """Create an agent without running ``__init__`` (no tools/workspace needed).

    Returns:
        A bare agent with only a logger and a setup tool name set.
    """
    agent = AsyncSimOptAgent.__new__(AsyncSimOptAgent)
    agent.logger = logging.getLogger("test_resume_space_change")
    agent._setup_name = "setup"
    agent.default_deck_filename = "input.in"
    return agent


# ---------------------------------------------------------------------------
# merge_run_specs
# ---------------------------------------------------------------------------
def _base_spec() -> dict[str, object]:
    """Return a base run-spec used by the merge tests.

    Returns:
        A run-spec mapping.
    """
    return {
        "setup_tool_name": "setup",
        "goal": "max",
        "total_evals": 5,
        "space": {"x": dict(SPACE["x"]), "n": dict(SPACE["n"])},
        "submit_args": {"a": 1, "b": 2},
        "setup_args": {"s": 1},
        "check_status_args": {"k": 1},
        "post_args": {"p": 1},
        "optimizer": {"model": {"noise_floor": 1e-4, "kind": "rbf"}},
        "diagnostics": {"enabled": True, "max_ticks_retained": 10},
    }


def test_merge_none_override_returns_copy_of_base() -> None:
    """A ``None`` override leaves the base content intact (as a new dict)."""
    base = _base_spec()
    merged = _bare_agent().merge_run_specs(base, None, SpaceChangePolicy())
    assert merged == base
    assert merged is not base


def test_merge_rejects_setup_tool_change() -> None:
    """Changing ``setup_tool_name`` is refused, same name is accepted."""
    agent = _bare_agent()
    with pytest.raises(ValueError, match="Cannot change setup_tool_name"):
        agent.merge_run_specs(
            _base_spec(), {"setup_tool_name": "other"}, SpaceChangePolicy()
        )
    merged = agent.merge_run_specs(
        _base_spec(), {"setup_tool_name": "setup"}, SpaceChangePolicy()
    )
    assert merged["setup_tool_name"] == "setup"


def test_merge_dict_blocks_are_merged_with_override_winning() -> None:
    """Dict-valued arg blocks are merged key by key; scalars are replaced."""
    override = {
        "goal": "min",
        "total_evals": 9,
        "submit_args": {"b": 3, "c": 4},
        "setup_args": {"t": 2},
        "check_status_args": {"k": 2},
        "post_args": {"q": 2},
        "optimizer": {"model": {"noise_floor": 1e-2}},
        "diagnostics": {"enabled": False},
    }
    merged = _bare_agent().merge_run_specs(_base_spec(), override, SpaceChangePolicy())
    assert merged["goal"] == "min"
    assert merged["total_evals"] == 9
    assert merged["submit_args"] == {"a": 1, "b": 3, "c": 4}
    assert merged["setup_args"] == {"s": 1, "t": 2}
    assert merged["check_status_args"] == {"k": 2}
    assert merged["post_args"] == {"p": 1, "q": 2}
    assert merged["optimizer"] == {"model": {"noise_floor": 1e-2, "kind": "rbf"}}
    assert merged["diagnostics"] == {"enabled": False, "max_ticks_retained": 10}


def test_merge_non_dict_base_blocks_are_replaced() -> None:
    """When the base block is absent, the override block is used as-is."""
    base = {"setup_tool_name": "setup", "space": {}}
    override = {
        "submit_args": {"a": 1},
        "setup_args": {"b": 1},
        "check_status_args": {"c": 1},
        "post_args": {"d": 1},
        "optimizer": {"acquisition": {"num_restarts": 3}},
        "diagnostics": {"enabled": False},
    }
    merged = _bare_agent().merge_run_specs(base, override, SpaceChangePolicy())
    for key, val in override.items():
        assert merged[key] == val


def test_merge_ignores_none_valued_overrides() -> None:
    """``None`` override values do not clobber base values."""
    merged = _bare_agent().merge_run_specs(
        _base_spec(), {"goal": None, "optimizer": None}, SpaceChangePolicy()
    )
    assert merged["goal"] == "max"
    assert merged["optimizer"] == {"model": {"noise_floor": 1e-4, "kind": "rbf"}}


def test_merge_space_additions_and_removals_follow_policy() -> None:
    """Space edits need the matching permission on the policy."""
    agent = _bare_agent()
    added = {"space": {**_base_spec()["space"], "y": SPACE["x"]}}
    with pytest.raises(ValueError, match=r"additions not allowed.*'y'"):
        agent.merge_run_specs(_base_spec(), added, SpaceChangePolicy())
    merged = agent.merge_run_specs(
        _base_spec(), added, SpaceChangePolicy(allow_additions=True)
    )
    assert list(merged["space"]) == ["x", "n", "y"]

    removed = {"space": {"x": SPACE["x"]}}
    with pytest.raises(ValueError, match=r"removals not allowed.*'n'"):
        agent.merge_run_specs(_base_spec(), removed, SpaceChangePolicy())
    merged = agent.merge_run_specs(
        _base_spec(), removed, SpaceChangePolicy(allow_removals=True)
    )
    assert list(merged["space"]) == ["x"]


def test_merge_space_override_requires_mappings() -> None:
    """A non-mapping space on either side is rejected."""
    agent = _bare_agent()
    with pytest.raises(ValueError, match="must be mappings"):
        agent.merge_run_specs({"space": None}, {"space": {"x": {}}}, SpaceChangePolicy())
    with pytest.raises(ValueError, match="must be mappings"):
        agent.merge_run_specs({"space": {"x": {}}}, {"space": [1]}, SpaceChangePolicy())


def test_merge_same_keys_new_bounds_needs_no_permission() -> None:
    """Changing bounds of existing dims is allowed under the default policy."""
    new_space = {
        "x": {"type": "real", "low": -1.0, "high": 1.0},
        "n": SPACE["n"],
    }
    merged = _bare_agent().merge_run_specs(
        _base_spec(), {"space": new_space}, SpaceChangePolicy()
    )
    assert merged["space"] == new_space


# ---------------------------------------------------------------------------
# _SpaceCodec
# ---------------------------------------------------------------------------
def test_from_space_json_defaults_and_errors() -> None:
    """Type defaults to real; unsupported types and empty choices fail."""
    codec = _SpaceCodec.from_space_json('{"a": {"low": 1, "high": 3}}')
    assert codec.dim == 1
    assert codec.dims[0].kind == "real"
    assert codec.dims[0].low == 1.0 and codec.dims[0].high == 3.0
    with pytest.raises(ValueError, match="Unsupported space type for a: bool"):
        _SpaceCodec.from_space_json('{"a": {"type": "Bool"}}')
    with pytest.raises(ValueError, match="missing choices"):
        _SpaceCodec.from_space_json('{"a": {"type": "cat", "choices": []}}')
    with pytest.raises(json.JSONDecodeError):
        _SpaceCodec.from_space_json("{not json")
    lb, ub = _codec().bounds01()
    assert lb.tolist() == [0.0] * 3 and ub.tolist() == [1.0] * 3


def test_encode_one_round_trip() -> None:
    """Encoding then decoding returns the original parameters."""
    codec = _codec()
    params = {"x": 2.5, "n": 4, "c": "b"}
    xs = codec.encode_one(params)
    assert xs == [0.25, 0.5, 0.5]
    assert codec.decode_one(xs) == params


def test_encode_one_clamps_and_validates() -> None:
    """Out-of-range values clamp to [0, 1]; unknown categories raise."""
    codec = _codec()
    assert codec.encode_one({"x": -5.0, "n": 100, "c": "c"}) == [0.0, 1.0, 1.0]
    assert codec.encode_one({"x": 99.0, "n": -3, "c": "a"}) == [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="not in choices for c"):
        codec.encode_one({"x": 1.0, "n": 3, "c": "zzz"})
    with pytest.raises(KeyError):
        codec.encode_one({"x": 1.0, "n": 3})


def test_encode_one_degenerate_int_and_single_choice() -> None:
    """A zero-width int range and a one-choice category encode to 0."""
    codec = _codec(
        {
            "n": {"type": "int", "low": 3, "high": 3},
            "c": {"type": "cat", "choices": ["only"]},
        }
    )
    assert codec.encode_one({"n": 3, "c": "only"}) == [0.0, 0.0]
    assert codec.decode_one([0.9, 0.9]) == {"n": 3, "c": "only"}


def test_decode_one_rounds_clamps_and_checks_length() -> None:
    """Decoding clamps inputs, rounds ints and picks the nearest category."""
    codec = _codec()
    assert codec.decode_one([-1.0, -1.0, -1.0]) == {"x": 0.0, "n": 2, "c": "a"}
    assert codec.decode_one([2.0, 2.0, 2.0]) == {"x": 10.0, "n": 6, "c": "c"}
    out = codec.decode_one([0.3, 0.37, 0.26])
    assert out["x"] == pytest.approx(3.0)
    assert out["n"] == 3  # 2 + 0.37 * 4 = 3.48 -> 3
    assert out["c"] == "b"  # 0.26 * 2 = 0.52 -> index 1
    with pytest.raises(AssertionError):
        codec.decode_one([0.1])


def test_encode_with_policy_exact_match_and_clamping() -> None:
    """With matching keys the policy encoder agrees with ``encode_one``."""
    codec = _codec()
    policy = SpaceChangePolicy()
    params = {"x": 2.5, "n": 4, "c": "b"}
    assert codec.encode_one_with_policy(params, policy) == codec.encode_one(params)
    clamped = codec.encode_one_with_policy({"x": 50.0, "n": -4, "c": "c"}, policy)
    assert clamped == [1.0, 0.0, 1.0]
    low = codec.encode_one_with_policy({"x": -50.0, "n": 99, "c": "a"}, policy)
    assert low == [0.0, 1.0, 0.0]


def test_encode_with_policy_degenerate_ranges() -> None:
    """Zero-width real and int ranges encode to 0 rather than dividing by 0."""
    codec = _codec(
        {
            "r": {"type": "real", "low": 1.0, "high": 1.0},
            "n": {"type": "int", "low": 4, "high": 4},
        }
    )
    xs = codec.encode_one_with_policy({"r": 1.0, "n": 4}, SpaceChangePolicy())
    assert xs == [0.0, 0.0]


def test_encode_with_policy_bad_category() -> None:
    """An unknown category value raises even with a permissive policy."""
    codec = _codec()
    policy = SpaceChangePolicy(allow_additions=True, allow_removals=True)
    with pytest.raises(ValueError, match="not in choices for c"):
        codec.encode_one_with_policy({"x": 1.0, "n": 3, "c": "nope"}, policy)


def test_encode_with_policy_additions() -> None:
    """Missing dims are filled with the (clamped) default or raise."""
    codec = _codec()
    params = {"x": 5.0}
    with pytest.raises(KeyError, match="Missing parameter for dim n"):
        codec.encode_one_with_policy(params, SpaceChangePolicy())
    policy = SpaceChangePolicy(allow_additions=True, default_new_param_normalized=0.25)
    assert codec.encode_one_with_policy(params, policy) == [0.5, 0.25, 0.25]
    high = SpaceChangePolicy(allow_additions=True, default_new_param_normalized=7.0)
    assert codec.encode_one_with_policy(params, high) == [0.5, 1.0, 1.0]
    neg = SpaceChangePolicy(allow_additions=True, default_new_param_normalized=-2.0)
    assert codec.encode_one_with_policy(params, neg) == [0.5, 0.0, 0.0]


def test_encode_with_policy_removals_and_metadata_keys() -> None:
    """Extra keys need allow_removals; submit metadata keys never do."""
    codec = _codec()
    base = {"x": 5.0, "n": 4, "c": "a"}
    expected = [0.5, 0.5, 0.0]
    with pytest.raises(KeyError, match="Unexpected parameter keys.*old"):
        codec.encode_one_with_policy({**base, "old": 1}, SpaceChangePolicy())
    policy = SpaceChangePolicy(allow_removals=True)
    assert codec.encode_one_with_policy({**base, "old": 1}, policy) == expected
    meta = {**base, "sim_title": "t", "job_script": "j.sh"}
    assert codec.encode_one_with_policy(meta, SpaceChangePolicy()) == expected
    # A real extra key alongside metadata still raises, and only names the real one.
    with pytest.raises(KeyError) as exc:
        codec.encode_one_with_policy({**meta, "old": 1}, SpaceChangePolicy())
    assert "old" in str(exc.value) and "sim_title" not in str(exc.value)


# ---------------------------------------------------------------------------
# Fake owning agent shared by resume / resubmit / collect tests
# ---------------------------------------------------------------------------
class _FakeOwner:
    """In-memory stand-in for the owning ``AsyncSimAgent``."""

    def __init__(self) -> None:
        """Create an owner with empty registries."""
        self._completed_jobs: dict[str, JobInfo] = {}
        self._active_jobs: dict[str, JobInfo] = {}
        self.jobs: dict[str, JobInfo] = {}
        self.submitted: list[dict[str, object]] = []
        self.fail_submit = False
        self.registry: str | None = None
        self.monitor_started = False
        self.post_result: object = None
        self.post_raises = False

    def reload_registry(self, path: str) -> None:
        """Record the registry path the agent was pointed at.

        Args:
            path: Registry file path.
        """
        self.registry = path

    async def start_job_monitor(self) -> None:
        """Record that the monitor was started."""
        self.monitor_started = True

    async def submit_job(self, **kwargs: object) -> str:
        """Record a submission and return a new job id.

        Args:
            **kwargs: Submission arguments.

        Returns:
            The new job id.
        """
        if self.fail_submit:
            raise RuntimeError("boom")
        self.submitted.append(kwargs)
        return f"new_{len(self.submitted)}"

    def get_job_info(self, job_id: str) -> JobInfo | None:
        """Look up a job.

        Args:
            job_id: Job id.

        Returns:
            The job info or ``None``.
        """
        return self.jobs.get(job_id)

    async def postprocess_job(self, job_id: str) -> object:
        """Return the configured postprocess result or raise.

        Args:
            job_id: Job id (unused).

        Returns:
            The configured result.
        """
        if self.post_raises:
            raise RuntimeError("post failed")
        return self.post_result


def _make_run(owner: _FakeOwner, goal: str = "max") -> OptimizationRun:
    """Create a small ``OptimizationRun`` bound to ``owner``.

    Args:
        owner: Fake owning agent.
        goal: Optimization direction.

    Returns:
        The run.
    """
    return OptimizationRun(
        run_id="r1",
        setup_tool_name="setup",
        codec=_codec(),
        goal=goal,
        total_evals=3,
        init_batch_size=2,
        max_concurrent_jobs=2,
        run_prefix="p",
        deck_filename="input.in",
        sim_output_file="sim.out",
        tick_seconds=0.1,
        owning_agent=owner,  # type: ignore[arg-type]
        registry_path="reg.json",
    )


def _add_inflight(
    run: OptimizationRun, owner: _FakeOwner, job_id: str, ji: JobInfo | None
) -> TrialRecord:
    """Register an in-flight trial and (optionally) its job info.

    Args:
        run: The run.
        owner: The fake owner.
        job_id: Job id.
        ji: Job info to expose via ``get_job_info`` or ``None``.

    Returns:
        The new trial record.
    """
    tr = TrialRecord(
        trial_id=len(run.trials),
        params={"x": 1.0, "n": 3, "c": "a"},
        x_normalized=[0.1, 0.25, 0.0],
        job_id=job_id,
        status="PENDING",
    )
    run.register_trial(tr)
    run.in_flight[job_id] = tr.trial_id
    if ji is not None:
        owner.jobs[job_id] = ji
    return tr


# ---------------------------------------------------------------------------
# _collect_completions
# ---------------------------------------------------------------------------
def test_collect_handles_every_outcome() -> None:
    """Each job outcome maps onto the right trial state and best tracking."""
    owner = _FakeOwner()
    run = _make_run(owner, goal="min")
    done = _add_inflight(
        run, owner, "j_ok", JobInfo("j_ok", JobStatus.COMPLETED, metric_value=4.0)
    )
    better = _add_inflight(
        run, owner, "j_ok2", JobInfo("j_ok2", JobStatus.COMPLETED, metric_value=1.5)
    )
    worse = _add_inflight(
        run, owner, "j_ok3", JobInfo("j_ok3", JobStatus.COMPLETED, metric_value=9.0)
    )
    running = _add_inflight(run, owner, "j_run", JobInfo("j_run", JobStatus.RUNNING))
    cancelled = _add_inflight(
        run,
        owner,
        "j_can",
        JobInfo("j_can", JobStatus.CANCELLED, cancel_reason="user"),
    )
    failed = _add_inflight(
        run, owner, "j_fail", JobInfo("j_fail", JobStatus.SIMULATION_FAIL)
    )
    unseen = _add_inflight(run, owner, "j_unseen", None)
    run.in_flight["j_ghost"] = 99  # no TrialRecord at all

    asyncio.run(_bare_agent()._collect_completions(run))

    assert done.status == "COMPLETED" and done.metric == 4.0
    assert better.metric == 1.5 and worse.metric == 9.0
    assert run.best_metric == 1.5  # goal is min
    assert run.best_params == better.params
    assert running.status == "RUNNING"
    assert cancelled.status == "CANCELLED" and cancelled.cancel_reason == "user"
    assert failed.status == "SIMULATION_FAIL" and failed.metric is None
    assert unseen.status == "PENDING"
    assert set(run.in_flight) == {"j_run", "j_unseen"}


def test_collect_postprocess_fallback_and_failures() -> None:
    """Missing metrics fall back to postprocessing; unusable ones mark FAILED."""
    owner = _FakeOwner()
    run = _make_run(owner)
    via_post = _add_inflight(run, owner, "a", JobInfo("a", JobStatus.COMPLETED))
    owner.post_result = {"metric": 7}
    agent = _bare_agent()
    asyncio.run(agent._collect_completions(run))
    assert via_post.status == "COMPLETED" and via_post.metric == 7.0
    assert run.best_metric == 7.0

    # Non-numeric postprocess output -> FAILED, best unchanged.
    bad = _add_inflight(run, owner, "b", JobInfo("b", JobStatus.COMPLETED))
    owner.post_result = {"metric": "n/a"}
    asyncio.run(agent._collect_completions(run))
    assert bad.status == "FAILED" and bad.metric is None

    # Postprocess raising -> FAILED too.
    boom = _add_inflight(run, owner, "c", JobInfo("c", JobStatus.COMPLETED))
    owner.post_raises = True
    asyncio.run(agent._collect_completions(run))
    assert boom.status == "FAILED"
    assert run.best_metric == 7.0


def test_collect_unconvertible_metric_value_uses_postprocess() -> None:
    """A metric_value that cannot be float()-ed triggers the fallback path."""
    owner = _FakeOwner()
    run = _make_run(owner)
    ji = JobInfo("a", JobStatus.COMPLETED)
    ji.metric_value = "oops"  # type: ignore[assignment]
    tr = _add_inflight(run, owner, "a", ji)
    owner.post_result = {"metric": 2.0}
    asyncio.run(_bare_agent()._collect_completions(run))
    assert tr.status == "COMPLETED" and tr.metric == 2.0


def test_collect_max_goal_keeps_highest() -> None:
    """With goal=max a lower later metric does not replace the best."""
    owner = _FakeOwner()
    run = _make_run(owner, goal="max")
    _add_inflight(run, owner, "a", JobInfo("a", JobStatus.COMPLETED, metric_value=5.0))
    _add_inflight(run, owner, "b", JobInfo("b", JobStatus.COMPLETED, metric_value=3.0))
    asyncio.run(_bare_agent()._collect_completions(run))
    assert run.best_metric == 5.0


# ---------------------------------------------------------------------------
# _resubmit_cancelled_trial
# ---------------------------------------------------------------------------
def _cancelled_trial(run: OptimizationRun) -> TrialRecord:
    """Register a CANCELLED trial with an old job id.

    Args:
        run: The run.

    Returns:
        The trial.
    """
    tr = TrialRecord(
        trial_id=3,
        params={"x": 1.0, "n": 3, "c": "a"},
        x_normalized=[0.1, 0.25, 0.0],
        job_id="old",
        status="CANCELLED",
        metric=None,
        cancel_reason="orchestrator_walltime",
    )
    run.register_trial(tr)
    return tr


def test_resubmit_archives_existing_dir_and_resubmits(tmp_path: Path) -> None:
    """An existing trial dir is archived and the trial goes back in flight."""
    owner = _FakeOwner()
    run = _make_run(owner)
    tr = _cancelled_trial(run)
    old_dir = tmp_path / "trial_0003"
    old_dir.mkdir()
    (old_dir / "marker.txt").write_text("old", encoding="utf-8")

    asyncio.run(_bare_agent()._resubmit_cancelled_trial(run, tr, str(tmp_path)))

    archives = list(tmp_path.glob("trial_0003_cancelled_*"))
    assert len(archives) == 1
    assert (archives[0] / "marker.txt").read_text(encoding="utf-8") == "old"
    assert (tmp_path / "trial_0003").is_dir()
    assert not (tmp_path / "trial_0003" / "marker.txt").exists()
    assert tr.job_id == "new_1" and tr.status == "PENDING"
    assert run.in_flight == {"new_1": 3}
    assert run.trials_by_job_id["new_1"] is tr
    sent = owner.submitted[0]
    assert sent["params"] == tr.params
    assert sent["run_dir"] == str(tmp_path / "trial_0003")
    assert sent["setup_tool_name"] == "setup"


def test_resubmit_archive_failure_is_tolerated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If archiving fails the trial is still resubmitted."""
    import smaug.agents.async_simoptagent as mod

    def _fail(src: str, dst: str) -> None:
        """Simulate a failing move.

        Args:
            src: Source path.
            dst: Destination path.
        """
        raise OSError("nope")

    monkeypatch.setattr(mod.shutil, "move", _fail)
    owner = _FakeOwner()
    run = _make_run(owner)
    tr = _cancelled_trial(run)
    (tmp_path / "trial_0003").mkdir()
    asyncio.run(_bare_agent()._resubmit_cancelled_trial(run, tr, str(tmp_path)))
    assert tr.status == "PENDING" and tr.job_id == "new_1"


def test_resubmit_failure_leaves_trial_cancelled(tmp_path: Path) -> None:
    """A failing resubmit leaves the trial CANCELLED and not in flight."""
    owner = _FakeOwner()
    owner.fail_submit = True
    run = _make_run(owner)
    tr = _cancelled_trial(run)
    asyncio.run(_bare_agent()._resubmit_cancelled_trial(run, tr, str(tmp_path)))
    assert tr.status == "CANCELLED" and tr.job_id == "old"
    assert run.in_flight == {}
    assert (tmp_path / "trial_0003").is_dir()


# ---------------------------------------------------------------------------
# resume_run
# ---------------------------------------------------------------------------
def _write_run_dir(
    root: Path,
    *,
    spec: dict[str, object] | None = None,
    registry: object = None,
    status: object = None,
    diag: object = None,
) -> Path:
    """Create a minimal run directory.

    Args:
        root: Directory to create files in.
        spec: Contents of run_spec.json (``None`` skips the file).
        registry: Contents of job_registry.json (``None`` skips the file; a
            string is written verbatim).
        status: Contents of status.json (``None`` skips the file).
        diag: Contents of bo_diagnostics.json (``None`` skips the file).

    Returns:
        The run directory.
    """
    root.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("run_spec.json", spec),
        ("job_registry.json", registry),
        ("status.json", status),
        ("bo_diagnostics.json", diag),
    ):
        if data is None:
            continue
        text = data if isinstance(data, str) else json.dumps(data)
        (root / name).write_text(text, encoding="utf-8")
    return root


def _resume_spec() -> dict[str, object]:
    """Return a run-spec suitable for resume tests.

    Returns:
        A run-spec mapping.
    """
    return {
        "setup_tool_name": "setup",
        "goal": "max",
        "total_evals": 4,
        "init_batch_size": 2,
        "max_concurrent_jobs": 2,
        "space": SPACE,
    }


def _resume(agent: AsyncSimOptAgent, run_dir: Path, **kw: object) -> str:
    """Run ``resume_run`` to completion.

    Args:
        agent: The agent.
        run_dir: Run directory.
        **kw: Extra ``resume_run`` keyword arguments.

    Returns:
        The resumed run id.
    """
    return asyncio.run(agent.resume_run(str(run_dir), "setup", **kw))  # type: ignore[arg-type]


def test_resume_missing_files(tmp_path: Path) -> None:
    """Missing directory, run_spec or registry each raise FileNotFoundError."""
    agent = _bare_agent()
    with pytest.raises(FileNotFoundError, match="run_dir not found"):
        _resume(agent, tmp_path / "nope")
    empty = _write_run_dir(tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="run_spec.json not found"):
        _resume(agent, empty)
    no_reg = _write_run_dir(tmp_path / "noreg", spec=_resume_spec())
    with pytest.raises(FileNotFoundError, match="job_registry.json not found"):
        _resume(agent, no_reg)


def test_resume_rejects_bad_specs_and_registries(tmp_path: Path) -> None:
    """Non-mapping spec, wrong setup tool, malformed registries are refused."""
    agent = _bare_agent()
    listy = _write_run_dir(tmp_path / "list", spec=[1], registry={"active_jobs": {}})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must contain a mapping"):
        _resume(agent, listy)

    good = _write_run_dir(
        tmp_path / "good", spec=_resume_spec(), registry={"active_jobs": {}}
    )
    with pytest.raises(ValueError, match="does not match original"):
        asyncio.run(agent.resume_run(str(good), "different"))

    corrupt = _write_run_dir(tmp_path / "bad", spec=_resume_spec(), registry="{oops")
    with pytest.raises(ValueError, match="malformed JSON"):
        _resume(agent, corrupt)

    wrong = _write_run_dir(
        tmp_path / "wrong", spec=_resume_spec(), registry={"something": 1}
    )
    with pytest.raises(ValueError, match="malformed: expected active/completed"):
        _resume(agent, wrong)


def test_resume_incompatible_space_without_policy(tmp_path: Path) -> None:
    """Adding or removing dims without a policy fails before touching state."""
    agent = _bare_agent()
    run_dir = _write_run_dir(
        tmp_path / "r", spec=_resume_spec(), registry={"completed_jobs": {}}
    )
    added = json.dumps({**SPACE, "y": SPACE["x"]})
    with pytest.raises(ValueError, match="additions not allowed"):
        _resume(agent, run_dir, space_json=added)
    removed = json.dumps({"x": SPACE["x"]})
    with pytest.raises(ValueError, match="removals not allowed"):
        _resume(agent, run_dir, space_json=removed)


def test_resume_merged_space_must_be_mapping(tmp_path: Path) -> None:
    """A run-spec without a mapping space is rejected after merging."""
    spec = _resume_spec()
    del spec["space"]
    run_dir = _write_run_dir(tmp_path / "r", spec=spec, registry={"active_jobs": {}})
    with pytest.raises(ValueError, match="'space' must be a mapping"):
        _resume(_bare_agent(), run_dir)


def test_resume_unknown_setup_tool(tmp_path: Path) -> None:
    """The setup tool must be the one this agent owns."""
    agent = _bare_agent()
    agent._setup_name = "other_setup"
    run_dir = _write_run_dir(
        tmp_path / "r", spec=_resume_spec(), registry={"active_jobs": {}}
    )
    with pytest.raises(ValueError, match="Unknown setup tool: setup"):
        _resume(agent, run_dir)


def _stub_orchestrator(
    agent: AsyncSimOptAgent, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[OptimizationRun], threading.Event]:
    """Replace ``_orchestrate_run`` with a stub that records the run.

    Args:
        agent: The agent to patch.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        The list receiving the run and an event set once the stub ran.
    """
    seen: list[OptimizationRun] = []
    event = threading.Event()

    async def _stub(run: OptimizationRun) -> None:
        """Record the run instead of orchestrating it.

        Args:
            run: The run passed by ``resume_run``.
        """
        seen.append(run)
        event.set()

    monkeypatch.setattr(agent, "_orchestrate_run", _stub)
    return seen, event


def test_resume_rebuilds_trials_and_resubmits_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume maps registry jobs to trials and relaunches walltime cancels."""
    owner = _FakeOwner()
    params = {"x": 5.0, "n": 4, "c": "b", "sim_title": "t"}
    owner._completed_jobs = {
        "ok": JobInfo("ok", JobStatus.COMPLETED, params=params, metric_value=2.0),
        "best": JobInfo(
            "best",
            JobStatus.COMPLETED,
            params={"x": 1.0, "n": 2, "c": "a"},
            metric_value=8.0,
        ),
        "bad": JobInfo("bad", JobStatus.SIMULATION_FAIL, params=params),
        "wall": JobInfo(
            "wall",
            JobStatus.CANCELLED,
            params=params,
            cancel_reason="orchestrator_walltime",
        ),
        "usr": JobInfo("usr", JobStatus.CANCELLED, params=params, cancel_reason="user"),
        # Params with an unexpected key and no policy -> encoding falls back to 0.5.
        "weird": JobInfo(
            "weird", JobStatus.COMPLETED, params={"zzz": 1}, metric_value=3.0
        ),
    }
    owner._active_jobs = {
        "pend": JobInfo("pend", JobStatus.PENDING, params=params),
        "runn": JobInfo("runn", JobStatus.RUNNING, params=params),
        "badenc": JobInfo("badenc", JobStatus.RUNNING, params={}),
    }
    agent = _bare_agent()
    agent._subagent = owner
    seen, event = _stub_orchestrator(agent, monkeypatch)
    run_dir = _write_run_dir(
        tmp_path / "run_xyz",
        spec={**_resume_spec(), "max_total_jobs": 50, "tick_seconds": 2},
        registry={"active_jobs": {}, "completed_jobs": {}},
        status={"run_id": "from_status"},
        diag={
            "ticks": [
                {"tick_index": 4, "resume_generation": 1},
                {"tick_index": 7, "resume_generation": 2},
                "garbage",
            ]
        },
    )

    run_id = _resume(agent, run_dir, goal="MIN", total_evals=6)
    assert event.wait(timeout=10)

    assert run_id == "from_status"
    assert owner.registry == str(run_dir / "job_registry.json")
    run = seen[0]
    assert run.goal == "min" and run.total_evals == 6
    assert run.max_total_jobs == 50 and run.tick_seconds == 2.0
    assert run.diagnostic_tick_index == 8
    assert run.diagnostic_resume_generation == 3
    by_job = dict(run.trials_by_job_id)  # still indexed under the old job ids
    assert by_job["ok"].status == "COMPLETED"
    assert by_job["ok"].x_normalized == [0.5, 0.5, 0.5]
    assert by_job["bad"].status == "FAILED"
    assert by_job["usr"].status == "CANCELLED"
    assert by_job["weird"].x_normalized == [0.5, 0.5, 0.5]
    assert by_job["pend"].status == "PENDING"
    assert by_job["runn"].status == "RUNNING"
    assert by_job["badenc"].x_normalized == [0.5, 0.5, 0.5]
    assert run.next_trial_idx == len(run.trials) == 9
    # Goal is min, so the smallest completed metric wins.
    assert run.best_metric == 2.0
    # Walltime-cancelled trial was resubmitted; user-cancelled one was not.
    assert by_job["wall"].status == "PENDING"
    assert by_job["wall"].job_id == "new_1"
    assert len(owner.submitted) == 1
    assert (run_dir / f"trial_{by_job['wall'].trial_id:04d}").is_dir()
    assert {"pend", "runn", "badenc", "new_1"} <= set(run.in_flight)
    assert "usr" not in run.in_flight


def test_resume_defaults_run_id_and_applies_space_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without status.json the dir name is the run id; policy fills new dims."""
    owner = _FakeOwner()
    owner._completed_jobs = {
        "a": JobInfo(
            "a",
            JobStatus.COMPLETED,
            params={"x": 5.0, "n": 4, "c": "b"},
            metric_value=1.0,
        )
    }
    agent = _bare_agent()
    agent._subagent = owner
    seen, event = _stub_orchestrator(agent, monkeypatch)
    run_dir = _write_run_dir(
        tmp_path / "opt-123",
        spec=_resume_spec(),
        registry={"completed_jobs": {}},
        status="not json",
    )
    new_space = json.dumps({**SPACE, "y": {"type": "real", "low": 0, "high": 4}})
    policy = SpaceChangePolicy(allow_additions=True, default_new_param_normalized=0.75)

    run_id = _resume(agent, run_dir, space_json=new_space, policy=policy)
    assert event.wait(timeout=10)

    assert run_id == "opt-123"
    run = seen[0]
    assert run.codec.dim == 4
    assert run.trials[0].x_normalized == [0.5, 0.5, 0.5, 0.75]
    assert run.diagnostic_tick_index == 0
    assert run.max_total_jobs is not None  # falls back to the module default
