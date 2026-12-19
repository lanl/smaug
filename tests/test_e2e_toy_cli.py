"""End-to-end tests of the ``smaug`` CLI driving real toy-Branin optimizations.

These exercise the production path (``cli`` -> ``optimize_runner`` ->
``AsyncSimOptAgent`` -> ``AsyncSimAgent`` -> toy tools) in-process, using the
tiny, fast configuration from ``conftest.py``. Assertions target the persisted
run artifacts (``status.json``, ``job_registry.json``, ``bo_diagnostics.json``,
``events.log``) and command output, never intermediate timing.
"""

import csv
import json
import signal
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import GP_JITTER_FILTER, ToyConfigs, find_run_dirs, write_yaml

from smaug import cli
from smaug.agents import async_simoptagent as so
from smaug.orchestrator import optimize_runner

pytestmark = pytest.mark.filterwarnings(GP_JITTER_FILTER)


def _load(path: Path) -> dict[str, object]:
    """Read a JSON object from ``path``.

    Args:
        path: JSON file to read.

    Returns:
        The decoded object.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_submit_completes_and_writes_artifacts(
    completed_run: tuple[ToyConfigs, Path],
) -> None:
    """A submit runs to completion and leaves consistent run artifacts."""
    _, run_dir = completed_run
    for name in (
        "status.json",
        "job_registry.json",
        "run_spec.json",
        "bo_diagnostics.json",
        "events.log",
        "toolpack.resolved.json",
    ):
        assert (run_dir / name).is_file(), name

    status = _load(run_dir / "status.json")
    assert status["done"] is True
    assert status["error"] is None
    assert status["completed"] == status["total_evals"] == 5
    assert status["in_flight"] == 0
    assert status["run_id"] == run_dir.name
    assert isinstance(status["best_metric"], float)
    assert set(status["best_params"]) == {"x1", "x2"}

    registry = _load(run_dir / "job_registry.json")
    completed = registry["completed_jobs"]
    assert len(completed) == 5
    assert registry["active_jobs"] == {}
    metrics = [job["metric_value"] for job in completed.values()]
    # The reported best is the minimum observed metric (goal: min).
    assert status["best_metric"] == pytest.approx(min(metrics))

    spec = _load(run_dir / "run_spec.json")
    assert spec["total_evals"] == 5
    assert spec["optimizer"]["sobol"]["seed"] == 0

    events = (run_dir / "events.log").read_text(encoding="utf-8")
    assert "run_started" in events
    assert "run_finished | state=completed" in events


def test_bo_diagnostics_cover_init_and_model_phases(
    completed_run: tuple[ToyConfigs, Path],
) -> None:
    """Diagnostics are recorded for the Sobol phase and for fitted-GP ticks."""
    _, run_dir = completed_run
    diag = _load(run_dir / "bo_diagnostics.json")
    ticks = diag["ticks"]
    assert ticks, "expected at least one diagnostics tick"
    indices = [t["tick_index"] for t in ticks]
    assert indices == sorted(indices)
    assert all(t["resume_generation"] == 0 for t in ticks)
    # With 3 Sobol + 2 BO trials, at least one tick fits a GP surrogate.
    assert any(t.get("gp") for t in ticks)


def test_status_prints_status_json(
    completed_run: tuple[ToyConfigs, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """``smaug status`` prints the run's status.json."""
    _, run_dir = completed_run
    assert cli.main(["status", "--run-dir", str(run_dir)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == _load(run_dir / "status.json")


def test_logs_prints_events(
    completed_run: tuple[ToyConfigs, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """``smaug logs`` prints the event log."""
    _, run_dir = completed_run
    assert cli.main(["logs", "--run-dir", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "run_started" in out
    assert "run_finished" in out


def test_logs_follow_stops_on_keyboard_interrupt(
    completed_run: tuple[ToyConfigs, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``smaug logs --follow`` exits cleanly when interrupted while waiting."""
    _, run_dir = completed_run

    def _interrupt(_seconds: float) -> None:
        """Stand in for the follow loop's sleep and simulate Ctrl-C."""
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", _interrupt)
    assert cli.main(["logs", "--run-dir", str(run_dir), "--follow"]) == 0
    assert "run_finished" in capsys.readouterr().out


def test_export_csv_default_and_explicit_path(
    completed_run: tuple[ToyConfigs, Path], tmp_path: Path
) -> None:
    """``smaug export-csv`` writes one row per completed job with all params."""
    _, run_dir = completed_run
    registry = _load(run_dir / "job_registry.json")["completed_jobs"]

    out = tmp_path / "explicit.csv"
    assert cli.main(["export-csv", "--run-dir", str(run_dir), "--out", str(out)]) == 0
    assert cli.main(["export-csv", "--run-dir", str(run_dir)]) == 0
    default = run_dir / "metrics.csv"

    for path in (out, default):
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows and set(rows[0]) == {"job_id", "x1", "x2", "metric"}
        assert {r["job_id"] for r in rows} == set(registry)
        for row in rows:
            job = registry[row["job_id"]]
            assert float(row["metric"]) == pytest.approx(job["metric_value"])
            assert float(row["x1"]) == pytest.approx(job["params"]["x1"])


def test_diagnose_text_json_and_out(
    completed_run: tuple[ToyConfigs, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``smaug diagnose`` renders text, JSON, and writes to ``--out``."""
    _, run_dir = completed_run

    assert cli.main(["diagnose", "--run-dir", str(run_dir)]) == 0
    text = capsys.readouterr().out
    assert f"BO Health Report — run {run_dir.name}" in text
    assert "HEADLINE:" in text

    assert cli.main(["diagnose", "--run-dir", str(run_dir), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["run_id"] == run_dir.name
    assert report["dim"] == 2
    assert report["param_names"] == ["x1", "x2"]
    assert report["degraded"] is False
    assert len(report["diagnostics"]) == 7  # diagnostics A-G

    out = tmp_path / "report.json"
    argv = ["diagnose", "--run-dir", str(run_dir), "--json", "--out", str(out)]
    assert cli.main(argv) == 0
    assert _load(out) == report


@pytest.mark.parametrize("command", ["status", "logs", "export-csv", "diagnose"])
def test_read_commands_reject_missing_run_dir(
    command: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Read-only commands return 2 when the run directory or its files are absent."""
    missing = tmp_path / "does-not-exist"
    assert cli.main([command, "--run-dir", str(missing)]) == 2
    assert "not found" in capsys.readouterr().out


@pytest.mark.parametrize("cancel", [False, True])
def test_stop_writes_flag(tmp_path: Path, cancel: bool) -> None:
    """``smaug stop`` writes a user stop.flag with the cancel directive."""
    argv = ["stop", "--run-dir", str(tmp_path)]
    if cancel:
        argv.append("--cancel-sim-jobs")
    assert cli.main(argv) == 0
    flag = _load(tmp_path / "stop.flag")
    assert flag == {"cancel_jobs": cancel, "cancel_reason": "user"}


def test_stop_rejects_missing_run_dir(tmp_path: Path) -> None:
    """``smaug stop`` returns 2 for a nonexistent run directory."""
    assert cli.main(["stop", "--run-dir", str(tmp_path / "nope")]) == 2


def test_resume_extends_budget_in_same_run(toy_configs: ToyConfigs) -> None:
    """Resuming with a larger budget continues the same run and its history."""
    assert toy_configs.submit() == 0
    run_dir = toy_configs.only_run_dir()
    first = _load(run_dir / "job_registry.json")["completed_jobs"]
    assert len(first) == 5

    override = write_yaml(toy_configs.root / "resume.yaml", {"total_evals": 7})
    argv = ["resume", "--toolpack", str(toy_configs.toolpack)]
    argv += ["--run-dir", str(run_dir), "--run-spec", str(override)]
    argv += ["--status-interval", "0.05"]
    assert cli.main(argv) == 0

    # Resume reuses the run directory rather than creating a new one.
    assert find_run_dirs(toy_configs.workspace) == [run_dir]

    status = _load(run_dir / "status.json")
    assert status["done"] is True
    assert status["completed"] == status["total_evals"] == 7

    resumed = _load(run_dir / "job_registry.json")["completed_jobs"]
    assert len(resumed) == 7
    # Every pre-resume job is preserved unchanged.
    for job_id, job in first.items():
        assert resumed[job_id]["metric_value"] == job["metric_value"]

    # The merged spec is persisted, and post-resume diagnostics continue the
    # tick counter in a new resume generation.
    assert _load(run_dir / "run_spec.json")["total_evals"] == 7
    ticks = _load(run_dir / "bo_diagnostics.json")["ticks"]
    generations = {t["resume_generation"] for t in ticks}
    assert generations == {0, 1}
    indices = [t["tick_index"] for t in ticks]
    assert indices == sorted(indices) and len(set(indices)) == len(indices)


class _StopOnFirstBusyTick:
    """``time`` stand-in that requests a stop once trials are in flight.

    The runner's status loop calls ``time.sleep`` between ticks. The first time
    it does so while ``status.json`` reports in-flight trials, this calls
    ``stop`` (a user ``smaug stop`` or a raised signal), then sleeps normally.

    ``in_flight`` counts ``run.in_flight``, which is filled only after a trial is
    registered. Triggering on the job registry instead (filled as soon as a job
    is submitted) would race trial registration; that window is covered on its
    own by ``test_walltime_stop_cancels_job_submitted_before_its_trial``.
    """

    def __init__(
        self, real: object, workspace: Path, stop: Callable[[Path], None]
    ) -> None:
        """Wrap the real ``time`` module.

        Args:
            real: The real ``time`` module.
            workspace: Toolpack workspace used to locate the run directory.
            stop: Called once with the run directory to request the stop.
        """
        self._real = real
        self._workspace = workspace
        self._stop = stop
        self.fired = False

    def sleep(self, seconds: float) -> None:
        """Request the stop on the first tick with in-flight trials, then sleep.

        Args:
            seconds: Seconds to sleep.
        """
        if not self.fired:
            for run_dir in find_run_dirs(self._workspace):
                status = run_dir / "status.json"
                if status.is_file() and _load(status).get("in_flight", 0) > 0:
                    self.fired = True
                    self._stop(run_dir)
        self._real.sleep(seconds)  # type: ignore[attr-defined]

    def __getattr__(self, name: str) -> object:
        """Delegate everything else to the real module.

        Args:
            name: Attribute name.

        Returns:
            The real module's attribute.
        """
        return getattr(self._real, name)


def _stop_then_resume(
    make_configs: Callable[..., ToyConfigs],
    monkeypatch: pytest.MonkeyPatch,
    stop: Callable[[Path], None],
) -> tuple[ToyConfigs, Path, dict[str, object]]:
    """Stop a toy run mid-flight, then resume it with a larger budget.

    Args:
        make_configs: Config factory fixture.
        monkeypatch: Used to install the stopping ``time`` stand-in.
        stop: Requests the stop, given the run directory.

    Returns:
        The configs, the run directory, and the registry as it was just
        before the resume.
    """
    # Slow simulations keep jobs in flight when the stop lands.
    configs = make_configs(setup_args={"sleep_seconds": 0.5})
    fake_time = _StopOnFirstBusyTick(optimize_runner.time, configs.workspace, stop)
    monkeypatch.setattr(optimize_runner, "time", fake_time)
    assert configs.submit() == 0
    assert fake_time.fired, "the stop was never requested"
    monkeypatch.undo()

    run_dir = configs.only_run_dir()
    stopped = _load(run_dir / "status.json")
    assert stopped["stopped"] is True
    assert stopped["completed"] < stopped["total_evals"]
    # The handled flag was consumed, so nothing is left to stop the resume.
    assert not (run_dir / "stop.flag").exists()
    before = _load(run_dir / "job_registry.json")

    override = write_yaml(configs.root / "resume.yaml", {"total_evals": 7})
    argv = ["resume", "--toolpack", str(configs.toolpack), "--run-dir", str(run_dir)]
    argv += ["--run-spec", str(override), "--status-interval", "0.05"]
    assert cli.main(argv) == 0
    return configs, run_dir, before


def test_resume_after_user_stop_runs_new_trials(
    make_configs: Callable[..., ToyConfigs], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run stopped with ``smaug stop`` resumes and completes its new budget.

    Regression test: the handled stop.flag used to stay in the run directory, so
    the resumed loop re-read it on its first tick and stopped without running.
    """

    def user_stop(run_dir: Path) -> None:
        """Issue ``smaug stop`` (no job cancellation) for ``run_dir``."""
        assert cli.main(["stop", "--run-dir", str(run_dir)]) == 0

    _, run_dir, _ = _stop_then_resume(make_configs, monkeypatch, user_stop)

    status = _load(run_dir / "status.json")
    assert status["done"] is True
    assert status["completed"] == status["total_evals"] == 7
    assert "stopped" not in status  # the resume itself ran to completion
    events = _events_after_resume(run_dir)
    assert "run_stop_requested" not in events
    assert "run_finished | state=completed" in events


def test_resume_after_walltime_stop_resubmits_cancelled_trials(
    make_configs: Callable[..., ToyConfigs], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SIGUSR1 (walltime) stop resumes, resubmitting the cancelled trials.

    Regression test for two bugs: the walltime stop.flag (``cancel_jobs: true``)
    used to survive, so the resume stopped and cancelled again instead of
    resubmitting; and once that was fixed, the resubmitted jobs' monitor was
    lost to a cross-event-loop race, so the resume hung.
    """

    def walltime(_run_dir: Path) -> None:
        """Deliver the SIGUSR1 the scheduler sends ahead of the walltime."""
        signal.raise_signal(signal.SIGUSR1)

    _, run_dir, before = _stop_then_resume(make_configs, monkeypatch, walltime)

    jobs_before = {**before["completed_jobs"], **before["active_jobs"]}
    cancelled = [
        j
        for j in jobs_before.values()
        if j["status"] == "CANCELLED"
        and j.get("cancel_reason") == "orchestrator_walltime"
    ]
    assert cancelled, "the walltime stop should have cancelled in-flight jobs"

    status = _load(run_dir / "status.json")
    assert status["done"] is True
    assert status["completed"] == status["total_evals"] == 7
    events = _events_after_resume(run_dir)
    assert "run_stop_requested" not in events
    assert "cancelling_simulation_jobs" not in events

    # Each walltime-cancelled trial was resubmitted (same params) and finished.
    after = _load(run_dir / "job_registry.json")["completed_jobs"]
    completed_params = [
        j["params"] for j in after.values() if j["status"] == "COMPLETED"
    ]
    for job in cancelled:
        assert job["params"] in completed_params


def test_walltime_stop_cancels_job_submitted_before_its_trial(
    make_configs: Callable[..., ToyConfigs], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop between job submission and trial registration still cancels the job.

    Regression test: ``_submit_one`` registers the TrialRecord only after
    ``submit_job`` has launched the job, and ``cancel_all_jobs`` used to walk
    only ``run.trials``, so a stop landing in between left the job running. The
    window is widened deterministically by delaying ``register_trial``. The
    resume must then rebuild that job's trial from the registry and resubmit it.
    """
    configs = make_configs(total_evals=3, setup_args={"sleep_seconds": 0.5})
    original = so.OptimizationRun.register_trial
    fired: list[str] = []

    def register_late(run: so.OptimizationRun, tr: so.TrialRecord) -> None:
        """Deliver the walltime signal before the first submitted trial exists."""
        if tr.job_id is not None and not fired:
            fired.append(str(tr.job_id))
            # The signal is handled on the main thread while this (the
            # orchestration thread) waits, so the stop runs inside the window.
            signal.raise_signal(signal.SIGUSR1)
            time.sleep(0.3)
        original(run, tr)

    monkeypatch.setattr(so.OptimizationRun, "register_trial", register_late)
    assert configs.submit() == 0
    monkeypatch.undo()
    assert fired, "no trial was submitted before the stop"

    run_dir = configs.only_run_dir()
    registry = _load(run_dir / "job_registry.json")
    assert registry["active_jobs"] == {}
    job = registry["completed_jobs"][fired[0]]
    assert job["status"] == "CANCELLED"
    assert job["cancel_reason"] == "orchestrator_walltime"

    # Resume rebuilds the trial from the registry and resubmits it.
    argv = ["resume", "--toolpack", str(configs.toolpack), "--run-dir", str(run_dir)]
    assert cli.main(argv + ["--status-interval", "0.05"]) == 0
    status = _load(run_dir / "status.json")
    assert status["completed"] == status["total_evals"] == 3
    after = _load(run_dir / "job_registry.json")["completed_jobs"]
    completed_params = [
        j["params"] for j in after.values() if j["status"] == "COMPLETED"
    ]
    assert job["params"] in completed_params


def _events_after_resume(run_dir: Path) -> str:
    """Return the events.log text written after the last ``run_resumed``.

    Args:
        run_dir: Run directory.

    Returns:
        The tail of the event log starting at the resume.
    """
    text = (run_dir / "events.log").read_text(encoding="utf-8")
    marker = text.rindex("run_resumed")
    return text[marker:]
