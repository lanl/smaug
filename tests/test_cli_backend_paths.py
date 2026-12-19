"""Tests for the submit-backend / resume-backend CLI paths and sbatch generation.

``sbatch`` is never executed: ``subprocess.run`` is replaced with a recorder that
returns a canned ``CompletedProcess`` (or raises), so the tests check return
codes, printed messages, files written to the run directory, and the argv that
would have been handed to ``sbatch``.
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import (
    MISSING_SETUP_TOOL_CASES,
    ToyConfigs,
    run_spec_dict,
    spec_missing_setup_tool,
    write_yaml,
)

from smaug import cli
from smaug.agents.async_simoptagent import AsyncSimOptAgent
from smaug.orchestrator import optimize_runner
from smaug.orchestrator.sbatch_generator import (
    generate_sbatch_script,
    load_submit_config,
)

SUBMIT_CONFIG: dict[str, object] = {"version": 1, "partition": "std", "time": "01:00:00"}


class FakeSbatch:
    """Recorder standing in for ``subprocess.run`` when cli calls ``sbatch``.

    Attributes:
        calls: Every argv list passed to the fake.
        stdout: Text returned as the command's stdout.
        error: Exception raised instead of returning, when set.
        pre_hook: Optional callable invoked with the argv before returning.
    """

    def __init__(self) -> None:
        """Create a recorder that reports a successful submission of job 123."""
        self.calls: list[list[str]] = []
        self.stdout = "Submitted batch job 123\n"
        self.error: BaseException | None = None
        self.pre_hook: Callable[[list[str]], None] | None = None

    def __call__(self, argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        """Record the call and emulate ``subprocess.run``.

        Args:
            argv: Command line that would be executed.
            **kwargs: Ignored ``subprocess.run`` keyword arguments.

        Returns:
            A completed process carrying ``self.stdout``.
        """
        self.calls.append(list(argv))
        if self.pre_hook is not None:
            self.pre_hook(argv)
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(argv, 0, stdout=self.stdout, stderr="")


@pytest.fixture
def sbatch(monkeypatch: pytest.MonkeyPatch) -> FakeSbatch:
    """Replace ``subprocess.run`` as seen by cli with a :class:`FakeSbatch`."""
    fake = FakeSbatch()
    monkeypatch.setattr(cli.subprocess, "run", fake)
    return fake


@pytest.fixture
def submit_yaml(tmp_path: Path) -> Path:
    """Write a minimal valid submit-config YAML and return its path."""
    return write_yaml(tmp_path / "submit.yaml", SUBMIT_CONFIG)


def submit_argv(configs: ToyConfigs, submit_cfg: Path) -> list[str]:
    """Build the ``submit-backend`` argv for ``configs``.

    Args:
        configs: Toy configuration paths.
        submit_cfg: Submit-config YAML path.

    Returns:
        The argument list for ``cli.main``.
    """
    return [
        "submit-backend",
        "--toolpack",
        str(configs.toolpack),
        "--run-spec",
        str(configs.run_spec),
        "--submit-config",
        str(submit_cfg),
    ]


def submit_run(configs: ToyConfigs, submit_cfg: Path, fake: FakeSbatch) -> Path:
    """Run a mocked ``submit-backend`` and return the created run directory.

    Args:
        configs: Toy configuration paths.
        submit_cfg: Submit-config YAML path.
        fake: The sbatch recorder (must already be installed).

    Returns:
        The run directory created by the command.
    """
    assert cli.main(submit_argv(configs, submit_cfg)) == 0
    assert len(fake.calls) == 1
    return configs.only_run_dir()


def resume_argv(configs: ToyConfigs, run_dir: Path, *extra: str) -> list[str]:
    """Build the ``resume-backend`` argv.

    Args:
        configs: Toy configuration paths.
        run_dir: Run directory to resume.
        *extra: Additional CLI arguments.

    Returns:
        The argument list for ``cli.main``.
    """
    base = ["resume-backend", "--toolpack", str(configs.toolpack)]
    return base + ["--run-dir", str(run_dir)] + list(extra)


@pytest.fixture
def submitted(
    toy_configs: ToyConfigs, submit_yaml: Path, sbatch: FakeSbatch
) -> tuple[ToyConfigs, Path]:
    """Create a run directory through a mocked ``submit-backend``.

    Returns:
        The configs and the run directory (with run_spec.json and
        submit_config.json present). The recorder's call list is cleared.
    """
    run_dir = submit_run(toy_configs, submit_yaml, sbatch)
    sbatch.calls.clear()
    return toy_configs, run_dir


# ---------------------------------------------------------------------------
# submit-backend
# ---------------------------------------------------------------------------
def test_submit_backend_success(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A successful submission writes script, job id, and config, and prints info."""
    run_dir = submit_run(toy_configs, submit_yaml, sbatch)
    script = run_dir / "orchestrator.sbatch"
    assert sbatch.calls == [["sbatch", str(script)]]
    text = script.read_text(encoding="utf-8")
    assert "#SBATCH --partition=std" in text
    assert "#SBATCH --job-name=smaug-opt-toy" in text
    assert "--resume" not in text
    assert f"--run-spec {toy_configs.run_spec}" in text
    assert script.stat().st_mode & 0o111
    assert (run_dir / "orchestrator_job_id.txt").read_text(encoding="utf-8") == "123"
    saved = json.loads((run_dir / "submit_config.json").read_text(encoding="utf-8"))
    assert saved["partition"] == "std"
    out = capsys.readouterr().out
    assert "Submitted orchestrator as SLURM job 123" in out
    assert f"Run directory: {run_dir}" in out


def test_submit_backend_bad_toolpack(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A missing toolpack exits 2 and never calls sbatch."""
    toy_configs.toolpack.unlink()
    assert cli.main(submit_argv(toy_configs, submit_yaml)) == 2
    assert "Error loading toolpack" in capsys.readouterr().out
    assert sbatch.calls == []


def test_submit_backend_bad_run_spec(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A run spec that is not a mapping exits 2."""
    toy_configs.run_spec.write_text("- just\n- a list\n", encoding="utf-8")
    assert cli.main(submit_argv(toy_configs, submit_yaml)) == 2
    assert "Error loading run-spec" in capsys.readouterr().out
    assert sbatch.calls == []


@pytest.mark.parametrize("case", MISSING_SETUP_TOOL_CASES)
def test_submit_backend_missing_setup_tool_name(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    """A run spec without a usable ``setup_tool_name`` exits 2 before sbatch."""
    write_yaml(toy_configs.run_spec, spec_missing_setup_tool(case))
    assert cli.main(submit_argv(toy_configs, submit_yaml)) == 2
    assert "run spec missing 'setup_tool_name'" in capsys.readouterr().out
    assert sbatch.calls == []


def test_submit_backend_bad_submit_config(
    toy_configs: ToyConfigs,
    tmp_path: Path,
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An invalid submit config (missing 'time') exits 2."""
    bad = write_yaml(tmp_path / "bad_submit.yaml", {"partition": "std"})
    assert cli.main(submit_argv(toy_configs, bad)) == 2
    assert "Error loading submit-config" in capsys.readouterr().out
    assert sbatch.calls == []


def test_submit_backend_prepare_failure(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failure creating the run directory exits 3."""

    def boom(**kwargs: object) -> tuple[str, str]:
        """Fail like an unwritable workspace."""
        raise OSError("disk full")

    monkeypatch.setattr(optimize_runner, "prepare_run_directory", boom)
    assert cli.main(submit_argv(toy_configs, submit_yaml)) == 3
    assert "Error preparing run directory: disk full" in capsys.readouterr().out
    assert sbatch.calls == []


def test_submit_backend_generate_failure(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failure generating the sbatch script exits 3."""

    def boom(**kwargs: object) -> str:
        """Fail like a template error."""
        raise KeyError("partition")

    monkeypatch.setattr(cli, "generate_sbatch_script", boom)
    assert cli.main(submit_argv(toy_configs, submit_yaml)) == 3
    assert "Error generating sbatch script" in capsys.readouterr().out
    assert sbatch.calls == []


def test_submit_backend_script_write_failure(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failure while chmod-ing the script exits 3 before sbatch is called."""

    def boom(path: str, mode: int) -> None:
        """Fail like a read-only filesystem."""
        raise PermissionError("read-only")

    monkeypatch.setattr(cli.os, "chmod", boom)
    assert cli.main(submit_argv(toy_configs, submit_yaml)) == 3
    assert "Error writing sbatch script" in capsys.readouterr().out
    assert sbatch.calls == []


def test_submit_backend_sbatch_missing(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``sbatch`` not on PATH exits 4 with an explanatory message."""
    sbatch.error = FileNotFoundError("sbatch")
    assert cli.main(submit_argv(toy_configs, submit_yaml)) == 4
    assert "'sbatch' command not found" in capsys.readouterr().out
    assert not (toy_configs.only_run_dir() / "orchestrator_job_id.txt").exists()


def test_submit_backend_sbatch_nonzero(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A non-zero sbatch exit exits 4 and shows sbatch's stderr."""
    sbatch.error = subprocess.CalledProcessError(1, "sbatch", stderr="invalid partition")
    assert cli.main(submit_argv(toy_configs, submit_yaml)) == 4
    assert "Error submitting job: invalid partition" in capsys.readouterr().out


def test_submit_backend_unparseable_output(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unparseable sbatch output only warns; the job id is recorded as unknown."""
    sbatch.stdout = "queued somehow"
    run_dir = submit_run(toy_configs, submit_yaml, sbatch)
    out = capsys.readouterr().out
    assert "Warning: Could not parse job ID" in out
    assert "sbatch output: queued somehow" in out
    assert "SLURM job unknown" in out
    job_file = run_dir / "orchestrator_job_id.txt"
    assert job_file.read_text(encoding="utf-8") == "unknown"


def test_submit_backend_bookkeeping_write_warnings(
    toy_configs: ToyConfigs,
    submit_yaml: Path,
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Failures writing job-id / submit-config files are warnings, not errors."""

    def block_files(argv: list[str]) -> None:
        """Occupy the bookkeeping file names with directories before they are written."""
        run_dir = Path(argv[1]).parent
        (run_dir / "orchestrator_job_id.txt").mkdir()
        (run_dir / "submit_config.json").mkdir()

    sbatch.pre_hook = block_files
    assert cli.main(submit_argv(toy_configs, submit_yaml)) == 0
    out = capsys.readouterr().out
    assert "Warning: Could not write orchestrator_job_id.txt" in out
    assert "Warning: Could not write submit_config.json" in out


# ---------------------------------------------------------------------------
# resume-backend
# ---------------------------------------------------------------------------
def test_resume_backend_success_saved_config(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Resume without overrides uses the saved submit config and no --run-spec."""
    configs, run_dir = submitted
    assert cli.main(resume_argv(configs, run_dir)) == 0
    script = run_dir / "orchestrator_resume.sbatch"
    assert sbatch.calls == [["sbatch", str(script)]]
    text = script.read_text(encoding="utf-8")
    assert "    --resume \\" in text
    assert f"--run-dir {run_dir}" in text
    assert "--run-spec" not in text
    assert "--allow-space" not in text
    assert "--new-param-default 0.5" in text
    resume_id = run_dir / "orchestrator_resume_job_id.txt"
    assert resume_id.read_text(encoding="utf-8") == "123"
    assert "Resumed orchestrator as SLURM job 123" in capsys.readouterr().out


def test_resume_backend_with_new_submit_config_and_override(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    tmp_path: Path,
) -> None:
    """A supplied submit config and override spec are used and persisted."""
    configs, run_dir = submitted
    new_cfg = write_yaml(
        tmp_path / "new_submit.yaml",
        {**SUBMIT_CONFIG, "partition": "gpu", "job_name": "again"},
    )
    override = write_yaml(
        tmp_path / "override.yaml", {"total_evals": 9, "run_prefix": "other"}
    )
    argv = resume_argv(
        configs, run_dir, "--submit-config", str(new_cfg), "--run-spec", str(override)
    )
    assert cli.main(argv) == 0
    text = (run_dir / "orchestrator_resume.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --partition=gpu" in text
    assert "#SBATCH --job-name=again" in text
    assert f"--run-spec {override}" in text
    saved = json.loads((run_dir / "submit_config.json").read_text(encoding="utf-8"))
    assert saved["partition"] == "gpu"


def test_resume_backend_missing_run_dir(
    toy_configs: ToyConfigs,
    tmp_path: Path,
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A nonexistent run directory exits 2."""
    assert cli.main(resume_argv(toy_configs, tmp_path / "nope")) == 2
    assert "Run directory not found" in capsys.readouterr().out
    assert sbatch.calls == []


def test_resume_backend_bad_toolpack(
    submitted: tuple[ToyConfigs, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A missing toolpack exits 2."""
    configs, run_dir = submitted
    configs.toolpack.unlink()
    assert cli.main(resume_argv(configs, run_dir)) == 2
    assert "Error loading toolpack" in capsys.readouterr().out


def test_resume_backend_bad_submit_config_arg(
    submitted: tuple[ToyConfigs, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A nonexistent --submit-config exits 2."""
    configs, run_dir = submitted
    argv = resume_argv(configs, run_dir, "--submit-config", str(tmp_path / "x.yaml"))
    assert cli.main(argv) == 2
    assert "Error loading submit-config" in capsys.readouterr().out


def test_resume_backend_no_saved_submit_config(
    submitted: tuple[ToyConfigs, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without --submit-config and without a saved copy, exit 2 with a hint."""
    configs, run_dir = submitted
    (run_dir / "submit_config.json").unlink()
    assert cli.main(resume_argv(configs, run_dir)) == 2
    out = capsys.readouterr().out
    assert "No submit_config.json found" in out
    assert "Please provide --submit-config" in out


def test_resume_backend_corrupt_saved_submit_config(
    submitted: tuple[ToyConfigs, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A corrupt saved submit_config.json exits 2."""
    configs, run_dir = submitted
    (run_dir / "submit_config.json").write_text("{not json", encoding="utf-8")
    assert cli.main(resume_argv(configs, run_dir)) == 2
    assert "Error loading saved submit_config.json" in capsys.readouterr().out


def test_resume_backend_missing_base_spec(
    submitted: tuple[ToyConfigs, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A run directory without run_spec.json is not a run: exit 2."""
    configs, run_dir = submitted
    (run_dir / "run_spec.json").unlink()
    assert cli.main(resume_argv(configs, run_dir)) == 2
    assert "run_spec.json not found" in capsys.readouterr().out


def test_resume_backend_corrupt_base_spec(
    submitted: tuple[ToyConfigs, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A non-mapping saved run_spec.json exits 2."""
    configs, run_dir = submitted
    (run_dir / "run_spec.json").write_text("[1, 2]", encoding="utf-8")
    assert cli.main(resume_argv(configs, run_dir)) == 2
    assert "Error loading base run_spec.json" in capsys.readouterr().out


def test_resume_backend_bad_override_spec(
    submitted: tuple[ToyConfigs, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A nonexistent override run-spec exits 2."""
    configs, run_dir = submitted
    argv = resume_argv(configs, run_dir, "--run-spec", str(tmp_path / "gone.yaml"))
    assert cli.main(argv) == 2
    assert "Error loading override run-spec" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["1.5", "-0.1"])
def test_resume_backend_new_param_default_range(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    """--new-param-default outside [0, 1] exits 2 without submitting."""
    configs, run_dir = submitted
    assert cli.main(resume_argv(configs, run_dir, "--new-param-default", value)) == 2
    assert "must be between 0.0 and 1.0" in capsys.readouterr().out
    assert sbatch.calls == []


def _spec_with_extra_param(name: str) -> dict[str, object]:
    """Return a toy run spec whose space gains an extra real parameter.

    Args:
        name: Name of the added parameter.

    Returns:
        The run-spec mapping.
    """
    spec = run_spec_dict()
    space = dict(spec["space"])  # type: ignore[call-overload]
    space[name] = {"type": "real", "low": 0.0, "high": 1.0}
    spec["space"] = space
    return spec


def test_resume_backend_addition_disallowed(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Adding a parameter without --allow-space-additions fails fast with 3."""
    configs, run_dir = submitted
    override = write_yaml(tmp_path / "add.yaml", _spec_with_extra_param("x3"))
    code = cli.main(resume_argv(configs, run_dir, "--run-spec", str(override)))
    assert code == 3
    assert "invalid parameter-space change on resume" in capsys.readouterr().out
    assert sbatch.calls == []
    assert not (run_dir / "orchestrator_resume.sbatch").exists()


def test_resume_backend_addition_allowed(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    tmp_path: Path,
) -> None:
    """With --allow-space-additions the policy flags reach the sbatch script."""
    configs, run_dir = submitted
    override = write_yaml(tmp_path / "add.yaml", _spec_with_extra_param("x3"))
    argv = resume_argv(
        configs,
        run_dir,
        "--run-spec",
        str(override),
        "--allow-space-additions",
        "--new-param-default",
        "0.25",
    )
    assert cli.main(argv) == 0
    text = (run_dir / "orchestrator_resume.sbatch").read_text(encoding="utf-8")
    assert "--allow-space-additions" in text
    assert "--allow-space-removals" not in text
    assert "--new-param-default 0.25" in text
    assert len(sbatch.calls) == 1


def test_resume_backend_removal_policy(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    tmp_path: Path,
) -> None:
    """Removing a parameter needs --allow-space-removals, which is forwarded."""
    configs, run_dir = submitted
    spec = run_spec_dict()
    spec["space"] = {"x1": {"type": "real", "low": -5.0, "high": 10.0}}
    override = write_yaml(tmp_path / "rm.yaml", spec)
    base = resume_argv(configs, run_dir, "--run-spec", str(override))
    assert cli.main(base) == 3
    assert sbatch.calls == []
    assert cli.main(base + ["--allow-space-removals"]) == 0
    text = (run_dir / "orchestrator_resume.sbatch").read_text(encoding="utf-8")
    assert "--allow-space-removals" in text
    assert "--allow-space-additions" not in text


def test_resume_backend_setup_tool_change_rejected(
    submitted: tuple[ToyConfigs, Path],
    tmp_path: Path,
) -> None:
    """Changing setup_tool_name is a ValueError from the merge: exit 3."""
    configs, run_dir = submitted
    override = write_yaml(tmp_path / "o.yaml", {"setup_tool_name": "different"})
    assert cli.main(resume_argv(configs, run_dir, "--run-spec", str(override))) == 3


def test_resume_backend_unexpected_validation_error(
    submitted: tuple[ToyConfigs, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A non-ValueError during validation is reported generically with exit 3."""

    def boom(self: AsyncSimOptAgent, *args: object) -> dict:
        """Fail with an unexpected error type."""
        raise RuntimeError("kaboom")

    monkeypatch.setattr(AsyncSimOptAgent, "merge_run_specs", boom)
    configs, run_dir = submitted
    assert cli.main(resume_argv(configs, run_dir)) == 3
    assert "Error validating resume run-spec: kaboom" in capsys.readouterr().out


def test_resume_backend_generate_failure(
    submitted: tuple[ToyConfigs, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failure generating the resume script exits 3."""

    def boom(**kwargs: object) -> str:
        """Fail like a template error."""
        raise KeyError("partition")

    monkeypatch.setattr(cli, "generate_sbatch_script", boom)
    configs, run_dir = submitted
    assert cli.main(resume_argv(configs, run_dir)) == 3
    assert "Error generating sbatch script" in capsys.readouterr().out


def test_resume_backend_script_write_failure(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failure writing the resume script exits 3 without calling sbatch."""

    def boom(path: str, mode: int) -> None:
        """Fail like a read-only filesystem."""
        raise PermissionError("read-only")

    monkeypatch.setattr(cli.os, "chmod", boom)
    configs, run_dir = submitted
    assert cli.main(resume_argv(configs, run_dir)) == 3
    assert "Error writing sbatch script" in capsys.readouterr().out
    assert sbatch.calls == []


def test_resume_backend_sbatch_missing(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``sbatch`` not on PATH exits 4."""
    sbatch.error = FileNotFoundError("sbatch")
    configs, run_dir = submitted
    assert cli.main(resume_argv(configs, run_dir)) == 4
    assert "'sbatch' command not found" in capsys.readouterr().out


def test_resume_backend_sbatch_nonzero(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A non-zero sbatch exit exits 4 and shows stderr."""
    sbatch.error = subprocess.CalledProcessError(1, "sbatch", stderr="no quota")
    configs, run_dir = submitted
    assert cli.main(resume_argv(configs, run_dir)) == 4
    assert "Error submitting job: no quota" in capsys.readouterr().out


def test_resume_backend_unparseable_output(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unparseable sbatch output warns and records job id 'unknown'."""
    sbatch.stdout = "???"
    configs, run_dir = submitted
    assert cli.main(resume_argv(configs, run_dir)) == 0
    assert "Warning: Could not parse job ID" in capsys.readouterr().out
    resume_id = run_dir / "orchestrator_resume_job_id.txt"
    assert resume_id.read_text(encoding="utf-8") == "unknown"


def test_resume_backend_bookkeeping_write_warnings(
    submitted: tuple[ToyConfigs, Path],
    sbatch: FakeSbatch,
    submit_yaml: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Failing to write the job id or update the submit config only warns."""
    configs, run_dir = submitted
    (run_dir / "submit_config.json").unlink()
    (run_dir / "submit_config.json").mkdir()
    (run_dir / "orchestrator_resume_job_id.txt").mkdir()
    argv = resume_argv(configs, run_dir, "--submit-config", str(submit_yaml))
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "Warning: Could not write orchestrator_resume_job_id.txt" in out
    assert "Warning: Could not update submit_config.json" in out


# ---------------------------------------------------------------------------
# cmd_resume argument forwarding / parser
# ---------------------------------------------------------------------------
def _capture_resume_main(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replace ``resume_main`` with a recorder returning 0.

    Args:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        The list that receives each argv passed to ``resume_main``.
    """
    seen: list[list[str]] = []

    def fake(argv: list[str]) -> int:
        """Record argv."""
        seen.append(list(argv))
        return 0

    monkeypatch.setattr(optimize_runner, "resume_main", fake)
    return seen


def test_cmd_resume_forwards_all_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every resume option is forwarded to ``resume_main``."""
    seen = _capture_resume_main(monkeypatch)
    argv = ["resume", "--toolpack", "tp.yaml", "--run-dir", "rd"]
    argv += ["--run-spec", "o.yaml", "--status-interval", "2.5"]
    argv += ["--allow-space-additions", "--allow-space-removals"]
    argv += ["--new-param-default", "0.3"]
    assert cli.main(argv) == 0
    assert seen == [
        [
            "--toolpack",
            "tp.yaml",
            "--run-dir",
            "rd",
            "--run-spec",
            "o.yaml",
            "--status-interval",
            "2.5",
            "--allow-space-additions",
            "--allow-space-removals",
            "--new-param-default",
            "0.3",
        ]
    ]


def test_cmd_resume_minimal_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without options only the defaults (new-param-default) are forwarded."""
    seen = _capture_resume_main(monkeypatch)
    assert cli.main(["resume", "--toolpack", "t", "--run-dir", "r"]) == 0
    assert seen == [["--toolpack", "t", "--run-dir", "r", "--new-param-default", "0.5"]]


def test_cmd_resume_without_optional_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A namespace lacking the optional attributes forwards just the basics."""
    seen = _capture_resume_main(monkeypatch)
    ns = argparse.Namespace(toolpack="t", run_dir="r", status_interval=None)
    assert cli.cmd_resume(ns) == 0
    assert seen == [["--toolpack", "t", "--run-dir", "r"]]


def test_build_parser_backend_defaults() -> None:
    """The backend subparsers expose the documented defaults and requirements."""
    parser = cli.build_parser()
    ns = parser.parse_args(["resume-backend", "--toolpack", "t", "--run-dir", "r"])
    assert ns.func is cli.cmd_resume_backend
    assert ns.submit_config is None
    assert ns.run_spec is None
    assert ns.allow_space_additions is False
    assert ns.allow_space_removals is False
    assert ns.new_param_default == 0.5
    sub = parser.parse_args(
        ["submit-backend", "--toolpack", "t", "--run-spec", "s", "--submit-config", "c"]
    )
    assert sub.func is cli.cmd_submit_backend
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["submit-backend", "--toolpack", "t"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# sbatch_generator
# ---------------------------------------------------------------------------
def _write_submit(tmp_path: Path, data: object) -> str:
    """Write ``data`` as YAML and return the path as a string.

    Args:
        tmp_path: Directory to write into.
        data: YAML-serializable content.

    Returns:
        The file path.
    """
    return str(write_yaml(tmp_path / "s.yaml", data))


def test_load_submit_config_defaults(tmp_path: Path) -> None:
    """Optional fields receive their documented defaults."""
    cfg = load_submit_config(_write_submit(tmp_path, SUBMIT_CONFIG))
    assert cfg["nodes"] == 1
    assert cfg["signal"] == "SIGUSR1@60"
    assert cfg["python_executable"] == sys.executable
    assert cfg["module_loads"] == []
    assert cfg["env_vars"] == {"PYTHONUNBUFFERED": "1"}
    assert cfg["job_name"] is None


def test_load_submit_config_empty_file(tmp_path: Path) -> None:
    """An empty file is treated as an empty mapping and misses required fields."""
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="'partition' missing"):
        load_submit_config(str(path))


def test_load_submit_config_missing_file(tmp_path: Path) -> None:
    """A missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="not found"):
        load_submit_config(str(tmp_path / "none.yaml"))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (["a"], "must be a mapping"),
        ({**SUBMIT_CONFIG, "version": 2}, "Unsupported submit_opt.yaml version"),
        ({"partition": "p"}, "'time' missing"),
        ({"time": "1:00:00"}, "'partition' missing"),
        ({**SUBMIT_CONFIG, "time": 60}, "'time' must be a string"),
        ({**SUBMIT_CONFIG, "nodes": 0}, "'nodes' must be a positive integer"),
        ({**SUBMIT_CONFIG, "nodes": "2"}, "'nodes' must be a positive integer"),
        (
            {**SUBMIT_CONFIG, "ntasks_per_node": 0},
            "'ntasks_per_node' must be a positive integer",
        ),
        (
            {**SUBMIT_CONFIG, "cpus_per_task": -1},
            "'cpus_per_task' must be a positive integer",
        ),
        ({**SUBMIT_CONFIG, "module_loads": "gcc"}, "'module_loads' must be a list"),
        ({**SUBMIT_CONFIG, "env_vars": ["A=1"]}, "'env_vars' must be a dictionary"),
        ({**SUBMIT_CONFIG, "conda_env": 3}, "'conda_env' must be a string or null"),
        (
            {**SUBMIT_CONFIG, "python_executable": 3},
            "'python_executable' must be a string or null",
        ),
    ],
)
def test_load_submit_config_validation(
    tmp_path: Path, data: object, message: str
) -> None:
    """Each invalid submit config is rejected with a specific message."""
    with pytest.raises(ValueError, match=message):
        load_submit_config(_write_submit(tmp_path, data))


def test_load_submit_config_empty_optional_blocks(tmp_path: Path) -> None:
    """Empty ``module_loads:`` / ``env_vars:`` keys (YAML null) mean "none".

    Regression test: a key followed only by commented-out items parses as null,
    which the loader used to reject as the wrong type.
    """
    path = tmp_path / "s.yaml"
    path.write_text(
        "version: 1\npartition: std\ntime: '01:00:00'\n"
        "module_loads:  # all items commented out\n  # - gcc/11.2.0\n"
        "env_vars:\n",
        encoding="utf-8",
    )
    cfg = load_submit_config(str(path))
    assert cfg["module_loads"] == []
    assert cfg["env_vars"] == {}
    # An empty list/mapping adds no module or export lines to the script.
    script = generate_sbatch_script("/t", "/r", cfg, "/run")
    assert "module load" not in script
    assert "export " not in script


def test_load_submit_config_null_python_executable(tmp_path: Path) -> None:
    """``python_executable: null`` is accepted by the validator."""
    data = {**SUBMIT_CONFIG, "python_executable": None}
    cfg = load_submit_config(_write_submit(tmp_path, data))
    assert cfg["python_executable"] is None


def test_generate_script_all_optional_directives(tmp_path: Path) -> None:
    """Every optional SLURM/environment setting shows up in the script."""
    data = {
        **SUBMIT_CONFIG,
        "account": "acct",
        "reservation": "resv",
        "qos": "high",
        "constraint": "cpu",
        "mail_type": "END",
        "mail_user": "me@example.com",
        "module_loads": ["gcc/11", "python/3.11"],
        "conda_env": "smaug",
        "env_vars": {"FOO": "bar"},
        "python_executable": "/opt/py",
        "output_pattern": "o_%j.txt",
        "error_pattern": "e_%j.txt",
        "signal": "SIGUSR2@30",
    }
    cfg = load_submit_config(_write_submit(tmp_path, data))
    script = generate_sbatch_script("/tp.yaml", "/rs.yaml", cfg, "/run", 2.0, "pfx")
    lines = script.splitlines()
    for expected in [
        "#!/bin/bash",
        "#SBATCH --account=acct",
        "#SBATCH --reservation=resv",
        "#SBATCH --qos=high",
        "#SBATCH --constraint=cpu",
        "#SBATCH --mail-type=END",
        "#SBATCH --mail-user=me@example.com",
        "#SBATCH --output=/run/o_%j.txt",
        "#SBATCH --error=/run/e_%j.txt",
        "#SBATCH --signal=SIGUSR2@30",
        "#SBATCH --job-name=smaug-opt-pfx",
        "module load gcc/11",
        "module load python/3.11",
        "conda activate smaug",
        "export FOO=bar",
        "cd /run",
        "/opt/py -m smaug.orchestrator.optimize_runner \\",
        "    --toolpack /tp.yaml \\",
        "    --run-spec /rs.yaml \\",
        "    --run-dir /run \\",
        "    --status-interval 2.0",
    ]:
        assert expected in lines
    assert not script.endswith("\\")


def test_generate_script_minimal_has_no_optional_sections() -> None:
    """With no optional settings the script omits those sections."""
    cfg = {
        "partition": "p",
        "time": "00:10:00",
        "nodes": 2,
        "ntasks_per_node": 3,
        "cpus_per_task": 4,
        "job_name": "named",
    }
    script = generate_sbatch_script("/t", "/r", cfg, "/run")
    assert "#SBATCH --nodes=2" in script
    assert "#SBATCH --ntasks-per-node=3" in script
    assert "#SBATCH --cpus-per-task=4" in script
    assert "#SBATCH --job-name=named" in script
    assert "--account" not in script
    assert "--mail" not in script
    assert "module load" not in script
    assert "conda" not in script
    assert "export" not in script
    assert f"{sys.executable} -m smaug.orchestrator.optimize_runner" in script


def test_generate_script_requires_run_spec_for_fresh_run() -> None:
    """A fresh run without a run-spec path is rejected."""
    with pytest.raises(ValueError, match="run_spec_path is required"):
        generate_sbatch_script("/t", None, dict(SUBMIT_CONFIG), "/run")


def test_generate_script_resume_without_policy() -> None:
    """Resume mode with no policy and no spec emits only the required flags."""
    cfg = {
        "partition": "p",
        "time": "00:10:00",
        "nodes": 1,
        "ntasks_per_node": 1,
        "cpus_per_task": 1,
    }
    script = generate_sbatch_script("/t", None, cfg, "/run", resume=True)
    assert "    --resume \\" in script
    assert "--run-spec" not in script
    assert "--allow-space" not in script
    assert "--new-param-default" not in script
    assert script.splitlines()[-1] == "    --status-interval 15.0"


def test_submit_config_yaml_roundtrip_matches_example() -> None:
    """The shipped example submit config loads and generates a script."""
    example = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "toy_cli"
        / "submit_opt_branin.yaml"
    )
    cfg = load_submit_config(str(example))
    assert cfg["module_loads"] == []
    assert cfg["job_name"] == "branin_opt"
    script = generate_sbatch_script("/t", "/r", cfg, "/run")
    assert "#SBATCH --job-name=branin_opt" in script
