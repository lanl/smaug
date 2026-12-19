"""Tests for the validation, stop-flag, and error paths of ``optimize_runner``.

``main`` and ``resume_main`` are called in-process. Most cases either fail
before any simulation starts (input validation) or are stopped on the first
loop iteration through a pre-written ``stop.flag`` in a pre-created run
directory (the "backend" mode), so they stay fast and deterministic. The
helpers (``_write_json_atomic``, ``_warn_on_toolpack_mismatch``, ...) are also
exercised directly.
"""

import json
import os
import shutil
import signal
import types
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from conftest import (
    GP_JITTER_FILTER,
    MISSING_SETUP_TOOL_CASES,
    ToyConfigs,
    run_spec_dict,
    spec_missing_setup_tool,
    write_yaml,
)

from smaug.agents.async_simoptagent import DiagnosticsConfig
from smaug.orchestrator import optimize_runner

# Full toy runs can emit a benign GPyTorch jitter warning (see conftest.py).
pytestmark = pytest.mark.filterwarnings(GP_JITTER_FILTER)

RUN_SUBDIR = "toy_setup_branin"


def _load(path: Path) -> dict[str, object]:
    """Read a JSON object from ``path``.

    Args:
        path: JSON file to read.

    Returns:
        The decoded object.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _events(run_dir: Path) -> str:
    """Return the text of a run directory's event log.

    Args:
        run_dir: Run directory.

    Returns:
        The ``events.log`` contents.
    """
    return (run_dir / "events.log").read_text(encoding="utf-8")


def _main_argv(configs: ToyConfigs, *extra: str) -> list[str]:
    """Build an argv for ``optimize_runner.main``.

    Args:
        configs: Toy configuration paths.
        *extra: Additional CLI arguments.

    Returns:
        The argument list.
    """
    argv = ["--toolpack", str(configs.toolpack), "--run-spec", str(configs.run_spec)]
    return argv + ["--status-interval", "0.05", *extra]


def _precreate_run_dir(configs: ToyConfigs, name: str = "opt-backend") -> Path:
    """Create a backend-style run directory with its config snapshots.

    Mirrors what ``prepare_run_directory`` leaves behind for an sbatch run.

    Args:
        configs: Toy configuration paths.
        name: Run directory (and run id) name.

    Returns:
        The created run directory.
    """
    run_dir = configs.workspace / RUN_SUBDIR / name
    run_dir.mkdir(parents=True)
    toolpack = yaml.safe_load(configs.toolpack.read_text(encoding="utf-8"))
    (run_dir / "toolpack.resolved.json").write_text(json.dumps(toolpack))
    (run_dir / "run_spec.json").write_text(json.dumps(run_spec_dict()))
    return run_dir


def _assert_stop_recorded(run_dir: Path, cancel_jobs: bool, reason: str) -> None:
    """Assert a handled stop was consumed and recorded in status.json.

    Args:
        run_dir: Run directory of the stopped run.
        cancel_jobs: Expected ``cancelled_jobs`` value.
        reason: Expected ``cancel_reason`` value.
    """
    # Consumed: renamed so a later resume does not re-read it as a new stop.
    assert not (run_dir / "stop.flag").exists()
    assert (run_dir / "stop.flag.handled").is_file()
    assert "stop_flag_consumed" in _events(run_dir)
    status = _load(run_dir / "status.json")
    assert status["stopped"] is True
    assert status["cancelled_jobs"] is cancel_jobs
    assert status["cancel_reason"] == reason
    assert "finished_at" in status


def _write_spec(configs: ToyConfigs, spec: object) -> None:
    """Overwrite the run-spec YAML of ``configs``.

    Args:
        configs: Toy configuration paths.
        spec: Object to serialize.
    """
    write_yaml(configs.run_spec, spec)


# ---------------------------------------------------------------------------
# main(): input validation
# ---------------------------------------------------------------------------


def test_main_missing_toolpack_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A toolpack path that does not exist is reported with code 2."""
    toy_configs.toolpack.unlink()
    assert optimize_runner.main(_main_argv(toy_configs)) == 2
    assert "Error loading toolpack" in capsys.readouterr().err


def test_main_invalid_toolpack_tool_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A toolpack whose tool import path is bad is reported with code 2."""
    data = yaml.safe_load(toy_configs.toolpack.read_text(encoding="utf-8"))
    data["tools"]["setup"] = "smaug.tools.toy.branin:no_such_function"
    write_yaml(toy_configs.toolpack, data)
    assert optimize_runner.main(_main_argv(toy_configs)) == 2
    assert "Error loading toolpack" in capsys.readouterr().err


def test_main_optimizer_agent_failure_returns_2(
    toy_configs: ToyConfigs,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failure constructing the optimizer agent is reported with code 2."""

    def boom(**kwargs: object) -> None:
        """Fail like a broken agent constructor.

        Args:
            **kwargs: Ignored constructor arguments.
        """
        raise RuntimeError("agent construction failed")

    monkeypatch.setattr(optimize_runner, "AsyncSimOptAgent", boom)
    assert optimize_runner.main(_main_argv(toy_configs)) == 2
    err = capsys.readouterr().err
    assert "Error creating optimizer agent: agent construction failed" in err


def test_main_missing_run_spec_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run-spec path that does not exist is reported with code 2."""
    toy_configs.run_spec.unlink()
    assert optimize_runner.main(_main_argv(toy_configs)) == 2
    assert "Error loading run spec" in capsys.readouterr().err


def test_main_non_mapping_run_spec_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run spec that is a YAML list is rejected."""
    _write_spec(toy_configs, ["not", "a", "mapping"])
    assert optimize_runner.main(_main_argv(toy_configs)) == 2
    err = capsys.readouterr().err
    assert "run spec YAML must be a mapping" in err


@pytest.mark.parametrize("case", MISSING_SETUP_TOOL_CASES)
def test_main_missing_setup_tool_name_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    """A run spec without a usable ``setup_tool_name`` is rejected up front."""
    _write_spec(toy_configs, spec_missing_setup_tool(case))
    assert optimize_runner.main(_main_argv(toy_configs)) == 2
    assert "run spec missing 'setup_tool_name'" in capsys.readouterr().err
    # Rejected before any run directory is created.
    assert not toy_configs.workspace.exists() or not any(
        toy_configs.workspace.rglob("opt-*")
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param(
            {"space": ["x1", "x2"]},
            "run spec 'space' must be a mapping",
            id="space-not-mapping",
        ),
        pytest.param(
            {"optimizer": ["not", "a", "mapping"]},
            "Error in run spec 'optimizer' block",
            id="optimizer-not-mapping",
        ),
        pytest.param(
            {"optimizer": {"acquisition": "nope"}},
            "Error in run spec 'optimizer' block",
            id="optimizer-acquisition-not-mapping",
        ),
        pytest.param(
            {"diagnostics": "nope"},
            "Error in run spec 'diagnostics' block",
            id="diagnostics-not-mapping",
        ),
    ],
)
def test_main_invalid_run_spec_fields_return_2(
    toy_configs: ToyConfigs,
    capsys: pytest.CaptureFixture[str],
    overrides: dict[str, object],
    message: str,
) -> None:
    """Each invalid run-spec field fails fast, before any run directory exists."""
    _write_spec(toy_configs, run_spec_dict(**overrides))
    assert optimize_runner.main(_main_argv(toy_configs)) == 2
    err = capsys.readouterr().err
    assert message in err
    # No run directory was created for a rejected spec.
    assert not (toy_configs.workspace / RUN_SUBDIR).exists()


def test_main_warns_when_max_total_jobs_missing(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """Omitting ``max_total_jobs`` prints a note about the default guard."""
    _write_spec(toy_configs, run_spec_dict(diagnostics=7))
    assert optimize_runner.main(_main_argv(toy_configs)) == 2
    err = capsys.readouterr().err
    assert "'max_total_jobs' not set in run spec" in err
    assert str(optimize_runner.DEFAULT_MAX_TOTAL_JOBS) in err


def test_main_no_note_when_max_total_jobs_set(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """An explicit ``max_total_jobs`` suppresses the default-guard note."""
    _write_spec(toy_configs, run_spec_dict(max_total_jobs=9, diagnostics=7))
    assert optimize_runner.main(_main_argv(toy_configs)) == 2
    assert "max_total_jobs" not in capsys.readouterr().err


def test_main_start_run_failure_returns_3(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown setup tool makes ``start_run`` fail with code 3 and a log."""
    _write_spec(toy_configs, run_spec_dict(setup_tool_name="no_such_tool"))
    assert optimize_runner.main(_main_argv(toy_configs)) == 3
    assert "Error starting optimization run" in capsys.readouterr().err
    run_dir = next((toy_configs.workspace / "toy_no_such_tool").iterdir())
    assert "run_start_failed" in _events(run_dir)


# ---------------------------------------------------------------------------
# main(): backend (pre-created run directory) mode
# ---------------------------------------------------------------------------


def test_main_backend_missing_run_dir_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A ``--run-dir`` that does not exist is rejected."""
    missing = toy_configs.workspace / RUN_SUBDIR / "opt-missing"
    assert optimize_runner.main(_main_argv(toy_configs, "--run-dir", str(missing))) == 2
    assert "Pre-created run directory not found" in capsys.readouterr().err


@pytest.mark.parametrize("missing_file", ["toolpack.resolved.json", "run_spec.json"])
def test_main_backend_missing_snapshot_returns_2(
    toy_configs: ToyConfigs,
    capsys: pytest.CaptureFixture[str],
    missing_file: str,
) -> None:
    """A pre-created run dir must hold both config snapshots."""
    run_dir = _precreate_run_dir(toy_configs)
    (run_dir / missing_file).unlink()
    assert optimize_runner.main(_main_argv(toy_configs, "--run-dir", str(run_dir))) == 2
    err = capsys.readouterr().err
    assert f"{missing_file} not found" in err


@pytest.mark.parametrize(
    ("payload", "expect_cancel", "reason"),
    [
        pytest.param(
            '{"cancel_jobs": true, "cancel_reason": "user"}', True, "user", id="cancel"
        ),
        pytest.param(
            '{"cancel_jobs": true, "cancel_reason": "orchestrator_walltime"}',
            True,
            "orchestrator_walltime",
            id="cancel-walltime",
        ),
        pytest.param('{"cancel_jobs": false}', False, "user", id="no-cancel"),
    ],
)
def test_main_backend_stop_flag_json(
    toy_configs: ToyConfigs,
    payload: str,
    expect_cancel: bool,
    reason: str,
) -> None:
    """A valid JSON ``stop.flag`` stops the run and honours ``cancel_jobs``."""
    run_dir = _precreate_run_dir(toy_configs)
    (run_dir / "stop.flag").write_text(payload)
    assert optimize_runner.main(_main_argv(toy_configs, "--run-dir", str(run_dir))) == 0

    events = _events(run_dir)
    assert "run_starting | using_precreated_directory=true" in events
    assert f"run_stop_requested | cancel_jobs={expect_cancel} | " in events
    assert f"cancel_reason={reason}" in events
    cancelling = f"cancelling_simulation_jobs | cancel_reason={reason}"
    assert (cancelling in events) is expect_cancel
    assert ("simulation_jobs_cancelled" in events) is expect_cancel
    assert "error_reading_stop_flag" not in events
    assert "run_finished | state=completed" in events
    # Jobs are cancelled once: the exit path no longer re-reads the flag.
    assert events.count("cancelling_simulation_jobs") == int(expect_cancel)

    status = _load(run_dir / "status.json")
    assert status["done"] is True
    _assert_stop_recorded(run_dir, expect_cancel, reason)
    # The backend path re-writes run_spec.json with the resolved optimizer block.
    assert "acquisition" in _load(run_dir / "run_spec.json")["optimizer"]
    assert _load(run_dir / "run_spec.json")["diagnostics"]["enabled"] is True


@pytest.mark.parametrize(
    ("payload", "expect_read_error"),
    [
        pytest.param("{ broken", True, id="malformed"),
        pytest.param("this is not a mapping", False, id="plain-text"),
        pytest.param("", False, id="empty-legacy"),
        pytest.param("[1, 2]", False, id="json-list"),
    ],
)
def test_main_backend_stop_flag_without_directive(
    toy_configs: ToyConfigs, payload: str, expect_read_error: bool
) -> None:
    """A flag with no usable directive is a plain stop that cancels nothing.

    Only content that cannot be parsed at all logs ``error_reading_stop_flag``;
    empty, plain-text and non-mapping flags are valid "just stop" requests.
    """
    run_dir = _precreate_run_dir(toy_configs)
    (run_dir / "stop.flag").write_text(payload)
    assert optimize_runner.main(_main_argv(toy_configs, "--run-dir", str(run_dir))) == 0

    events = _events(run_dir)
    assert "run_stop_requested | cancel_jobs=False | cancel_reason=user" in events
    assert ("error_reading_stop_flag" in events) is expect_read_error
    assert "cancelling_simulation_jobs" not in events
    assert "run_finished | state=completed" in events
    _assert_stop_recorded(run_dir, False, "user")


def test_main_backend_yaml_stop_flag_cancels(toy_configs: ToyConfigs) -> None:
    """A YAML-formatted stop.flag is parsed by the fallback reader."""
    run_dir = _precreate_run_dir(toy_configs)
    (run_dir / "stop.flag").write_text("cancel_jobs: true\ncancel_reason: user\n")
    assert optimize_runner.main(_main_argv(toy_configs, "--run-dir", str(run_dir))) == 0
    events = _events(run_dir)
    assert "run_stop_requested | cancel_jobs=True | cancel_reason=user" in events
    # Regression: the exit path used to re-read the flag as JSON only, logging a
    # spurious read error (and cancelling a second time).
    assert "error_reading_stop_flag" not in events
    assert events.count("cancelling_simulation_jobs") == 1
    _assert_stop_recorded(run_dir, True, "user")


def test_main_backend_workspace_derived_from_run_dir(
    toy_configs: ToyConfigs, tmp_path: Path
) -> None:
    """In backend mode the workspace is the run dir's grandparent, not the toolpack's."""
    other_ws = tmp_path / "other_ws"
    run_dir = other_ws / RUN_SUBDIR / "opt-elsewhere"
    run_dir.mkdir(parents=True)
    shutil.copy(toy_configs.toolpack, run_dir / "toolpack.resolved.json")
    (run_dir / "run_spec.json").write_text(json.dumps(run_spec_dict()))
    (run_dir / "stop.flag").write_text('{"cancel_jobs": true}')

    assert optimize_runner.main(_main_argv(toy_configs, "--run-dir", str(run_dir))) == 0
    assert "run_finished | state=completed" in _events(run_dir)
    # Nothing was created in the toolpack's own workspace.
    assert not toy_configs.workspace.exists()


# ---------------------------------------------------------------------------
# main(): signals, KeyboardInterrupt and unexpected errors
# ---------------------------------------------------------------------------


def test_main_keyboard_interrupt_marks_interrupted(
    toy_configs: ToyConfigs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C in the status loop returns 0 and records ``interrupted``."""

    def interrupt(*args: object) -> None:
        """Simulate the user pressing Ctrl-C during a status write.

        Args:
            *args: Ignored.
        """
        raise KeyboardInterrupt

    monkeypatch.setattr(optimize_runner, "_drain_and_write_diagnostics", interrupt)
    assert optimize_runner.main(_main_argv(toy_configs)) == 0

    run_dir = toy_configs.only_run_dir()
    assert "keyboard_interrupt | stopping" in _events(run_dir)
    status = _load(run_dir / "status.json")
    assert status["interrupted"] is True
    assert status["done"] is True


def test_main_unexpected_error_returns_3(
    toy_configs: ToyConfigs,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unexpected exception in the status loop returns 3 and is logged."""

    def explode(*args: object) -> None:
        """Fail like a bug inside the status loop.

        Args:
            *args: Ignored.
        """
        raise RuntimeError("kaboom")

    monkeypatch.setattr(optimize_runner, "_drain_and_write_diagnostics", explode)
    assert optimize_runner.main(_main_argv(toy_configs)) == 3

    assert "Unexpected error during optimization: kaboom" in capsys.readouterr().err
    assert "unexpected_error | error=kaboom" in _events(toy_configs.only_run_dir())


class _SignalOnSleep:
    """Stand-in for the ``time`` module that raises a signal on first sleep."""

    def __init__(self, real: types.ModuleType, signum: int) -> None:
        """Remember the real module and the signal to raise.

        Args:
            real: The real ``time`` module to delegate to.
            signum: Signal number to raise on the first ``sleep``.
        """
        self._real = real
        self._signum = signum
        self._fired = False

    def sleep(self, seconds: float) -> None:
        """Raise the signal once, then sleep normally.

        Args:
            seconds: Seconds to sleep.
        """
        if not self._fired:
            self._fired = True
            signal.raise_signal(self._signum)
        self._real.sleep(seconds)

    def __getattr__(self, name: str) -> object:
        """Delegate every other attribute to the real module.

        Args:
            name: Attribute name.

        Returns:
            The attribute of the real ``time`` module.
        """
        return getattr(self._real, name)


def test_main_sigusr1_writes_stop_flag_and_cancels_jobs(
    toy_configs: ToyConfigs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIGUSR1 mid-run writes a walltime stop.flag and cancels simulation jobs."""
    fake_time = _SignalOnSleep(optimize_runner.time, signal.SIGUSR1)
    monkeypatch.setattr(optimize_runner, "time", fake_time)
    assert optimize_runner.main(_main_argv(toy_configs)) == 0

    run_dir = toy_configs.only_run_dir()
    events = _events(run_dir)
    assert "signal_received | signal=SIGUSR1" in events
    assert "stop_flag_written | cancel_jobs=True" in events
    assert "run_marked_done" in events
    assert "cancelling_simulation_jobs | cancel_reason=orchestrator_walltime" in events
    assert "simulation_jobs_cancelled" in events
    # The handler's flag is handled on the exit path, then consumed.
    flag = _load(run_dir / "stop.flag.handled")
    assert flag["cancel_reason"] == "orchestrator_walltime"
    assert flag["signal"] == "SIGUSR1"
    _assert_stop_recorded(run_dir, True, "orchestrator_walltime")


# ---------------------------------------------------------------------------
# Signal handler internals
# ---------------------------------------------------------------------------


class _Task:
    """Minimal asyncio-task stand-in for the signal handler."""

    def __init__(self, fail: bool) -> None:
        """Configure whether ``cancel`` raises.

        Args:
            fail: Whether ``cancel`` should raise.
        """
        self.fail = fail
        self.cancelled = False

    def done(self) -> bool:
        """Report the task as still running.

        Returns:
            Always ``False``.
        """
        return False

    def cancel(self) -> None:
        """Cancel the task, or raise if configured to fail."""
        if self.fail:
            raise RuntimeError("cannot cancel")
        self.cancelled = True


@pytest.mark.parametrize("fail", [False, True])
def test_signal_handler_unknown_signal_and_task_cancel(
    tmp_path: Path, fail: bool
) -> None:
    """The handler tolerates an unknown signal number and a failing cancel."""
    task = _Task(fail)
    run = types.SimpleNamespace(done=False)
    agent = types.SimpleNamespace(run_task=task)
    optimize_runner._setup_signal_handlers(str(tmp_path), run, agent)

    handler = signal.getsignal(signal.SIGUSR1)
    assert callable(handler)
    handler(9999, None)

    assert run.done is True
    events = (tmp_path / "events.log").read_text(encoding="utf-8")
    assert "signal_received | signal=9999" in events
    if fail:
        assert "error_cancelling_task | error=cannot cancel" in events
    else:
        assert task.cancelled
        assert "orchestration_task_cancelled" in events


def test_signal_handler_stop_flag_write_failure(tmp_path: Path) -> None:
    """If stop.flag cannot be written the handler logs it and still stops."""
    # Make "stop.flag" a directory so opening it for writing fails.
    (tmp_path / "stop.flag").mkdir()
    run = types.SimpleNamespace(done=False)
    agent = types.SimpleNamespace(run_task=None)
    optimize_runner._setup_signal_handlers(str(tmp_path), run, agent)

    handler = signal.getsignal(signal.SIGTERM)
    assert callable(handler)
    handler(int(signal.SIGTERM), None)

    assert run.done is True
    events = (tmp_path / "events.log").read_text(encoding="utf-8")
    assert "signal_received | signal=SIGTERM" in events
    assert "error_writing_stop_flag" in events


# ---------------------------------------------------------------------------
# resume_main()
# ---------------------------------------------------------------------------


def _resume_argv(configs: ToyConfigs, run_dir: Path, *extra: str) -> list[str]:
    """Build an argv for ``optimize_runner.resume_main``.

    Args:
        configs: Toy configuration paths (toolpack).
        run_dir: Run directory to resume.
        *extra: Additional CLI arguments.

    Returns:
        The argument list.
    """
    argv = ["--toolpack", str(configs.toolpack), "--run-dir", str(run_dir)]
    return argv + ["--status-interval", "0.05", *extra]


@pytest.fixture
def resumable(
    completed_run: tuple[ToyConfigs, Path], tmp_path: Path
) -> Callable[..., tuple[ToyConfigs, Path]]:
    """Factory for a private copy of the completed toy run.

    Returns:
        A callable ``() -> (configs, run_dir)`` where ``run_dir`` is a fresh
        copy that a test may resume and modify freely.
    """
    src_configs, src_run_dir = completed_run

    def _copy() -> tuple[ToyConfigs, Path]:
        """Copy the completed run under a new workspace.

        Returns:
            The configs (pointing at the new workspace) and the copied run dir.
        """
        root = tmp_path / "resume"
        workspace = root / "ws"
        run_dir = workspace / RUN_SUBDIR / src_run_dir.name
        shutil.copytree(src_run_dir, run_dir)
        toolpack = yaml.safe_load(src_configs.toolpack.read_text(encoding="utf-8"))
        toolpack["workspace"] = str(workspace)
        configs = ToyConfigs(
            root=root,
            workspace=workspace,
            toolpack=write_yaml(root / "toolpack.yaml", toolpack),
            run_spec=write_yaml(root / "override.yaml", {"total_evals": 6}),
        )
        return configs, run_dir

    return _copy


def test_resume_missing_run_dir_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """Resuming a directory that does not exist is rejected."""
    missing = toy_configs.root / "nope"
    assert optimize_runner.resume_main(_resume_argv(toy_configs, missing)) == 2
    assert "run_dir not found" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["-0.1", "1.5"])
def test_resume_bad_new_param_default_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    """``--new-param-default`` outside [0, 1] is rejected."""
    run_dir = toy_configs.root / "run"
    run_dir.mkdir()
    argv = _resume_argv(toy_configs, run_dir, f"--new-param-default={value}")
    assert optimize_runner.resume_main(argv) == 2
    assert "--new-param-default must be between" in capsys.readouterr().out


def test_resume_missing_saved_spec_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run directory without ``run_spec.json`` cannot be resumed."""
    run_dir = toy_configs.root / "run"
    run_dir.mkdir()
    assert optimize_runner.resume_main(_resume_argv(toy_configs, run_dir)) == 2
    assert "run_spec.json not found in run_dir" in capsys.readouterr().out


def test_resume_corrupt_saved_spec_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A saved run spec that is not a mapping is rejected."""
    run_dir = toy_configs.root / "run"
    run_dir.mkdir()
    (run_dir / "run_spec.json").write_text("[1, 2, 3]")
    assert optimize_runner.resume_main(_resume_argv(toy_configs, run_dir)) == 2
    assert "Failed to load base run_spec.json" in capsys.readouterr().out


def test_resume_missing_override_spec_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """An override run-spec path that does not exist is rejected."""
    run_dir = toy_configs.root / "run"
    run_dir.mkdir()
    (run_dir / "run_spec.json").write_text(json.dumps(run_spec_dict()))
    missing = toy_configs.root / "missing.yaml"
    argv = _resume_argv(toy_configs, run_dir, "--run-spec", str(missing))
    assert optimize_runner.resume_main(argv) == 2
    assert "override run-spec not found" in capsys.readouterr().out


def test_resume_invalid_override_spec_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """An override run spec that is not a mapping is rejected."""
    run_dir = toy_configs.root / "run"
    run_dir.mkdir()
    (run_dir / "run_spec.json").write_text(json.dumps(run_spec_dict()))
    bad = write_yaml(toy_configs.root / "bad.yaml", ["a", "list"])
    argv = _resume_argv(toy_configs, run_dir, "--run-spec", str(bad))
    assert optimize_runner.resume_main(argv) == 2
    assert "Failed to load override run-spec" in capsys.readouterr().out


def test_resume_merge_failure_returns_3(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """An override that removes a parameter without the flag fails to merge."""
    run_dir = toy_configs.root / "run"
    run_dir.mkdir()
    (run_dir / "run_spec.json").write_text(json.dumps(run_spec_dict()))
    override = write_yaml(
        toy_configs.root / "override.yaml",
        {"space": {"x1": {"type": "real", "low": -5.0, "high": 10.0}}},
    )
    argv = _resume_argv(toy_configs, run_dir, "--run-spec", str(override))
    assert optimize_runner.resume_main(argv) == 3
    assert "Failed to merge run-specs" in capsys.readouterr().out


@pytest.mark.parametrize("case", MISSING_SETUP_TOOL_CASES)
def test_resume_missing_setup_tool_name_returns_2(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    """A merged spec without a usable ``setup_tool_name`` is rejected."""
    run_dir = toy_configs.root / "run"
    run_dir.mkdir()
    spec = spec_missing_setup_tool(case)
    (run_dir / "run_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    assert optimize_runner.resume_main(_resume_argv(toy_configs, run_dir)) == 2
    assert "missing 'setup_tool_name'" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("override", "message"),
    [
        pytest.param(
            {"optimizer": {"acquisition": "nope"}},
            "Error in merged run spec 'optimizer' block",
            id="optimizer",
        ),
        pytest.param(
            {"diagnostics": "nope"},
            "Error in merged run spec 'diagnostics' block",
            id="diagnostics",
        ),
    ],
)
def test_resume_invalid_merged_blocks_return_3(
    toy_configs: ToyConfigs,
    capsys: pytest.CaptureFixture[str],
    override: dict[str, object],
    message: str,
) -> None:
    """Invalid merged optimizer/diagnostics blocks fail fast with code 3."""
    run_dir = toy_configs.root / "run"
    run_dir.mkdir()
    (run_dir / "run_spec.json").write_text(json.dumps(run_spec_dict()))
    path = write_yaml(toy_configs.root / "override.yaml", override)
    argv = _resume_argv(toy_configs, run_dir, "--run-spec", str(path))
    code = optimize_runner.resume_main(argv)
    out = capsys.readouterr().out
    assert message in out
    assert code == 3


def test_resume_run_failure_returns_4(
    toy_configs: ToyConfigs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run directory with no persisted run state fails inside ``resume_run``."""
    run_dir = toy_configs.root / "run"
    run_dir.mkdir()
    (run_dir / "run_spec.json").write_text(json.dumps(run_spec_dict()))
    assert optimize_runner.resume_main(_resume_argv(toy_configs, run_dir)) == 4
    assert "Failed to resume run" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("payload", "expect_cancel", "expect_read_error"),
    [
        pytest.param('{"cancel_jobs": true, "cancel_reason": "user"}', True, False),
        pytest.param('{"cancel_jobs": false}', False, False),
        pytest.param("{ broken", False, True),
        pytest.param("", False, False),
    ],
    ids=["cancel", "no-cancel", "malformed", "empty-legacy"],
)
def test_resume_stop_flag(
    resumable: Callable[..., tuple[ToyConfigs, Path]],
    payload: str,
    expect_cancel: bool,
    expect_read_error: bool,
) -> None:
    """A flag written while no orchestrator runs is honored by the next resume.

    This is the queued-job case: ``smaug stop`` on a resume job still waiting in
    SLURM. The flag is consumed once handled.
    """
    configs, run_dir = resumable()
    (run_dir / "stop.flag").write_text(payload)
    argv = _resume_argv(configs, run_dir, "--run-spec", str(configs.run_spec))
    assert optimize_runner.resume_main(argv) == 0

    events = _events(run_dir)
    assert "run_resumed | run_id=" in events
    assert f"run_stop_requested | cancel_jobs={expect_cancel} | " in events
    assert ("cancelling_simulation_jobs" in events) is expect_cancel
    assert ("error_reading_stop_flag" in events) is expect_read_error
    assert "run_finished | state=completed" in events
    reason = "user"
    _assert_stop_recorded(run_dir, expect_cancel, reason)

    merged = _load(run_dir / "run_spec.json")
    assert merged["total_evals"] == 6
    assert _load(run_dir / "status.json")["done"] is True


def test_resume_warns_on_toolpack_version_change(
    resumable: Callable[..., tuple[ToyConfigs, Path]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Resuming with a changed saved toolpack warns but still proceeds."""
    configs, run_dir = resumable()
    # Loading a toolpack requires version 1, so tamper with the saved snapshot.
    snapshot = run_dir / "toolpack.resolved.json"
    saved = _load(snapshot)
    saved["version"] = 2
    saved["tools"] = {"setup": saved["tools"]["setup"]}
    snapshot.write_text(json.dumps(saved))
    (run_dir / "stop.flag").write_text('{"cancel_jobs": true}')

    argv = _resume_argv(configs, run_dir, "--run-spec", str(configs.run_spec))
    assert optimize_runner.resume_main(argv) == 0
    err = capsys.readouterr().err
    assert "toolpack version mismatch on resume | saved=2 current=1" in err
    assert "toolpack tool names changed on resume" in err
    events = _events(run_dir)
    assert "warning | toolpack version mismatch" in events
    assert "warning | toolpack tool names changed" in events
    # The snapshot is refreshed with the toolpack actually used.
    assert _load(snapshot)["version"] == 1


def test_resume_keyboard_interrupt(
    resumable: Callable[..., tuple[ToyConfigs, Path]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl-C while a resumed run is active returns 0 and marks it interrupted."""

    def interrupt(*args: object) -> None:
        """Simulate the user pressing Ctrl-C during a status write.

        Args:
            *args: Ignored.
        """
        raise KeyboardInterrupt

    configs, run_dir = resumable()
    monkeypatch.setattr(optimize_runner, "_drain_and_write_diagnostics", interrupt)
    argv = _resume_argv(configs, run_dir, "--run-spec", str(configs.run_spec))
    assert optimize_runner.resume_main(argv) == 0

    assert "keyboard_interrupt | stopping" in _events(run_dir)
    assert _load(run_dir / "status.json")["interrupted"] is True


def test_resume_unexpected_error_returns_3(
    resumable: Callable[..., tuple[ToyConfigs, Path]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unexpected exception in the resumed status loop returns 3."""

    def explode(*args: object) -> None:
        """Fail like a bug inside the status loop.

        Args:
            *args: Ignored.
        """
        raise RuntimeError("kaboom")

    configs, run_dir = resumable()
    monkeypatch.setattr(optimize_runner, "_drain_and_write_diagnostics", explode)
    argv = _resume_argv(configs, run_dir, "--run-spec", str(configs.run_spec))
    assert optimize_runner.resume_main(argv) == 3

    assert "Unexpected error during optimization: kaboom" in capsys.readouterr().err
    assert "unexpected_error | error=kaboom" in _events(run_dir)


def test_resume_without_run_registered_returns_5(
    resumable: Callable[..., tuple[ToyConfigs, Path]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """If ``resume_run`` leaves no active run, the runner reports an internal error."""
    configs, run_dir = resumable()

    async def no_op_resume(self: object, *args: object, **kwargs: object) -> str:
        """Pretend to resume without registering a run.

        Args:
            self: The agent instance.
            *args: Ignored.
            **kwargs: Ignored.

        Returns:
            A run id.
        """
        return "opt-fake"

    monkeypatch.setattr(optimize_runner.AsyncSimOptAgent, "resume_run", no_op_resume)
    argv = _resume_argv(configs, run_dir, "--run-spec", str(configs.run_spec))
    assert optimize_runner.resume_main(argv) == 5
    assert "resumed run not registered" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# _warn_on_toolpack_mismatch
# ---------------------------------------------------------------------------


def test_toolpack_mismatch_without_snapshot_is_noop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """No saved toolpack means nothing to compare and nothing is logged."""
    optimize_runner._warn_on_toolpack_mismatch(str(tmp_path), {"version": 1})
    assert capsys.readouterr().err == ""
    assert not (tmp_path / "events.log").exists()


def test_toolpack_mismatch_unreadable_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A corrupt snapshot is reported but never blocks the resume."""
    (tmp_path / "toolpack.resolved.json").write_text("{not json")
    optimize_runner._warn_on_toolpack_mismatch(str(tmp_path), {"version": 1})
    assert "could not read saved toolpack" in capsys.readouterr().err
    assert "toolpack_compare_skipped" in _events(tmp_path)


def test_toolpack_mismatch_non_mapping_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A snapshot that is not a JSON object is silently ignored."""
    (tmp_path / "toolpack.resolved.json").write_text("[1, 2]")
    optimize_runner._warn_on_toolpack_mismatch(str(tmp_path), {"version": 1})
    assert capsys.readouterr().err == ""


def test_toolpack_mismatch_identical_is_quiet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Identical version and tool names produce no warnings."""
    saved = {"version": 1, "tools": {"setup": "a:b", "submit": "a:c"}}
    (tmp_path / "toolpack.resolved.json").write_text(json.dumps(saved))
    # Tool *implementations* may change without triggering a warning.
    current = {"version": 1, "tools": {"setup": "x:y", "submit": "x:z"}}
    optimize_runner._warn_on_toolpack_mismatch(str(tmp_path), current)
    assert capsys.readouterr().err == ""
    assert not (tmp_path / "events.log").exists()


def test_toolpack_mismatch_reports_version_and_tool_changes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Version bumps and changed tool-name sets are both warned about."""
    saved = {"version": 1, "tools": {"setup": "a:b", "submit": "a:c"}}
    (tmp_path / "toolpack.resolved.json").write_text(json.dumps(saved))
    current = {"version": 2, "tools": {"setup": "a:b", "cancel": "a:d"}}
    optimize_runner._warn_on_toolpack_mismatch(str(tmp_path), current)

    err = capsys.readouterr().err
    assert "toolpack version mismatch on resume | saved=1 current=2" in err
    assert "saved=['setup', 'submit'] current=['cancel', 'setup']" in err
    events = _events(tmp_path)
    assert "warning | toolpack version mismatch" in events
    assert "warning | toolpack tool names changed" in events


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def test_write_json_atomic_roundtrip(tmp_path: Path) -> None:
    """The atomic writer produces the file and leaves no temp file behind."""
    target = tmp_path / "diag.json"
    optimize_runner._write_json_atomic(str(target), {"a": [1, 2]})
    assert _load(target) == {"a": [1, 2]}
    assert not (tmp_path / "diag.json.tmp").exists()


def test_write_json_atomic_replace_failure_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the rename fails, the temp file is removed and the old file is kept."""
    target = tmp_path / "diag.json"
    target.write_text('{"old": true}')

    def fail_replace(src: str, dst: str) -> None:
        """Fail like a rename on a broken filesystem.

        Args:
            src: Source path.
            dst: Destination path.
        """
        raise OSError("replace failed")

    monkeypatch.setattr(optimize_runner.os, "replace", fail_replace)
    optimize_runner._write_json_atomic(str(target), {"new": True})

    assert _load(target) == {"old": True}
    assert not (tmp_path / "diag.json.tmp").exists()


def test_write_json_atomic_cleanup_failure_is_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even if the temp-file cleanup fails, nothing propagates."""

    def fail(*args: object) -> None:
        """Fail like a filesystem call that errors.

        Args:
            *args: Ignored.
        """
        raise OSError("boom")

    monkeypatch.setattr(optimize_runner.os, "replace", fail)
    monkeypatch.setattr(optimize_runner.os, "remove", fail)
    target = tmp_path / "diag.json"
    optimize_runner._write_json_atomic(str(target), {"new": True})
    assert not target.exists()


def test_write_json_atomic_ignores_fsync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ``fsync`` error is tolerated and the file is still written."""

    def fail_fsync(fd: int) -> None:
        """Fail like a filesystem without fsync support.

        Args:
            fd: File descriptor.
        """
        raise OSError("no fsync")

    monkeypatch.setattr(optimize_runner.os, "fsync", fail_fsync)
    target = tmp_path / "diag.json"
    optimize_runner._write_json_atomic(str(target), {"ok": 1})
    assert _load(target) == {"ok": 1}


def test_write_json_swallows_errors(tmp_path: Path) -> None:
    """The best-effort writer ignores an unwritable destination."""
    optimize_runner._write_json(str(tmp_path / "missing" / "x.json"), {"a": 1})
    assert not (tmp_path / "missing").exists()


def test_append_event_swallows_errors(tmp_path: Path) -> None:
    """Logging an event to a missing directory does not raise."""
    optimize_runner._append_event(str(tmp_path / "missing"), "hello")
    assert not (tmp_path / "missing").exists()


def test_load_run_spec_errors(tmp_path: Path) -> None:
    """``load_run_spec`` rejects missing files and non-mapping documents."""
    with pytest.raises(FileNotFoundError):
        optimize_runner.load_run_spec(str(tmp_path / "nope.yaml"))
    listing = write_yaml(tmp_path / "list.yaml", [1, 2])
    with pytest.raises(ValueError, match="must be a mapping"):
        optimize_runner.load_run_spec(str(listing))
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    assert optimize_runner.load_run_spec(str(empty)) == {}


def test_downsample_ticks_factor_below_two_is_clamped() -> None:
    """A downsample factor under 2 behaves like 2 and keeps first and tail."""
    ticks = [{"tick_index": i} for i in range(20)]
    result = optimize_runner._downsample_ticks(ticks, 8, 0)
    assert len(result) <= 8
    assert result[0] == ticks[0]
    assert result[-1] == ticks[-1]
    indices = [t["tick_index"] for t in result]
    assert indices == sorted(indices)


def _fake_run(enabled: bool = True) -> types.SimpleNamespace:
    """Build a minimal object resembling an ``OptimizationRun``.

    Args:
        enabled: Whether diagnostics persistence is enabled.

    Returns:
        A namespace with the attributes the runner reads.
    """
    diagnostics = DiagnosticsConfig.from_dict({"enabled": enabled})
    dims = [types.SimpleNamespace(name="x1"), types.SimpleNamespace(name="x2")]
    return types.SimpleNamespace(
        diagnostics=diagnostics,
        run_id="opt-test",
        goal="min",
        codec=types.SimpleNamespace(dim=2, dims=dims),
        optimizer=None,
    )


class _FakeAgent:
    """Agent stand-in that hands out a fixed list of diagnostics records."""

    def __init__(self, records: list[dict]) -> None:
        """Store the records to drain.

        Args:
            records: Records returned (once) by ``drain_diagnostics``.
        """
        self.records = records
        self.drained = 0

    def drain_diagnostics(self) -> list[dict]:
        """Hand over the pending records.

        Returns:
            The pending records (the buffer is then emptied).
        """
        self.drained += 1
        records, self.records = self.records, []
        return records

    def diagnostics_reference(self) -> dict:
        """Return a fixed reference block.

        Returns:
            A small reference mapping.
        """
        return {"ref": 1}


def test_drain_diagnostics_disabled_leaves_records(tmp_path: Path) -> None:
    """With diagnostics disabled nothing is drained or written."""
    agent = _FakeAgent([{"tick_index": 0}])
    optimize_runner._drain_and_write_diagnostics(
        str(tmp_path), agent, _fake_run(enabled=False)
    )
    assert agent.drained == 0
    assert not (tmp_path / "bo_diagnostics.json").exists()


def test_drain_diagnostics_no_records_writes_nothing(tmp_path: Path) -> None:
    """An empty drain does not create the diagnostics file."""
    agent = _FakeAgent([])
    optimize_runner._drain_and_write_diagnostics(str(tmp_path), agent, _fake_run())
    assert agent.drained == 1
    assert not (tmp_path / "bo_diagnostics.json").exists()


def test_drain_diagnostics_appends_and_keeps_reference(tmp_path: Path) -> None:
    """Records are appended across drains and the first reference is kept."""
    run = _fake_run()
    path = tmp_path / "bo_diagnostics.json"
    optimize_runner._drain_and_write_diagnostics(
        str(tmp_path), _FakeAgent([{"tick_index": 0}]), run
    )
    optimize_runner._drain_and_write_diagnostics(
        str(tmp_path), _FakeAgent([{"tick_index": 1}]), run
    )
    data = _load(path)
    assert [t["tick_index"] for t in data["ticks"]] == [0, 1]
    assert data["reference"] == {"ref": 1}
    assert data["param_names"] == ["x1", "x2"]
    assert data["dim"] == 2
    assert data["optimizer_resolved"] == {}


def test_drain_diagnostics_recovers_from_corrupt_file(tmp_path: Path) -> None:
    """A corrupt existing diagnostics file is replaced, not propagated."""
    path = tmp_path / "bo_diagnostics.json"
    path.write_text("{corrupt")
    optimize_runner._drain_and_write_diagnostics(
        str(tmp_path), _FakeAgent([{"tick_index": 5}]), _fake_run()
    )
    assert [t["tick_index"] for t in _load(path)["ticks"]] == [5]


def test_drain_diagnostics_never_raises(tmp_path: Path) -> None:
    """A failing agent does not escape from the drain helper."""

    class _Broken:
        """Agent whose drain always fails."""

        def drain_diagnostics(self) -> list[dict]:
            """Fail like a buggy agent.

            Raises:
                RuntimeError: Always.
            """
            raise RuntimeError("drain failed")

    optimize_runner._drain_and_write_diagnostics(str(tmp_path), _Broken(), _fake_run())
    assert not os.path.exists(tmp_path / "bo_diagnostics.json")
