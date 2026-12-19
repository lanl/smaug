"""Shared pytest fixtures for end-to-end tests built on the toy Branin tools.

The toy toolset (``smaug.tools.toy.branin``) runs each "simulation" as a short
local subprocess, so a complete optimization run needs no scheduler. The
fixtures here write a deliberately tiny, fast toolpack and run spec, drive real
runs in-process (so pytest-cov measures them), and undo the process-global side
effects a run leaves behind:

- ``optimize_runner.main`` / ``resume_main`` install SIGINT/SIGTERM/SIGUSR1
  handlers; left in place they would hijack Ctrl-C for the rest of the session.
- The toy tools keep every launched ``Popen`` in ``branin._PROCESSES``; a child
  still running at teardown would leak a process and trigger a
  ``ResourceWarning`` (which ``filterwarnings = error`` turns into a failure).
"""

import contextlib
import glob
import logging
import os
import signal
import threading
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from smaug import cli
from smaug.tools.toy import branin

# Signals the optimize runner installs handlers for (optimize_runner.py).
_RUNNER_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)

# Keyword used by run specs/toolpacks for the toy tools; kept in one place so the
# fixtures and the tests agree on names.
SETUP_TOOL = "setup_branin"
RUN_PREFIX = "toy"

# Warning filter for modules that run full toy optimizations. On tiny training
# sets GPyTorch sometimes needs diagonal jitter for the Cholesky factorization
# and emits a NumericalWarning; that is the library working as intended, not a
# SMAUG failure, but ``filterwarnings = error`` would otherwise make those runs
# flaky. Apply with ``pytestmark = pytest.mark.filterwarnings(GP_JITTER_FILTER)``.
GP_JITTER_FILTER = (
    "ignore:A not p.d., added jitter:linear_operator.utils.warnings.NumericalWarning"
)


@contextlib.contextmanager
def preserve_runner_state() -> Generator[None]:
    """Restore signal handlers and reap toy subprocesses on exit.

    Yields:
        Control to the wrapped block.
    """
    saved = {sig: signal.getsignal(sig) for sig in _RUNNER_SIGNALS}
    try:
        yield
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)
        # Reap every toy child: terminate stragglers, and wait() on all so each
        # Popen has a returncode and is not reported as still running at GC.
        for proc in list(branin._PROCESSES.values()):
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)
        branin._PROCESSES.clear()


# Loggers that attach a StreamHandler per agent instance (async_simagent.py and
# async_simoptagent.py). Each handler binds to the stderr current at construction,
# which under pytest is a per-test capture stream that is closed afterwards.
_AGENT_LOGGERS = ("AsyncSimAgent", "AsyncSimOptAgent")


@contextlib.contextmanager
def contain_background_activity() -> Generator[None]:
    """Join leftover agent threads and detach per-test log handlers on exit.

    A run stopped through ``stop.flag``, an interrupt, or a stubbed loop can
    return while its daemon orchestration/monitor threads finish their last
    tick; those threads are joined so they cannot log after the test ends.
    Handlers added during the block are removed, and handlers left from earlier
    tests whose streams are already closed are dropped up front, so no record is
    ever written to a closed capture stream ("I/O operation on closed file").

    Yields:
        Control to the wrapped block.
    """
    loggers = [logging.getLogger(name) for name in _AGENT_LOGGERS]
    for logger in loggers:
        for handler in list(logger.handlers):
            if getattr(getattr(handler, "stream", None), "closed", False):
                logger.removeHandler(handler)
    handlers_before = [list(logger.handlers) for logger in loggers]
    threads_before = set(threading.enumerate())
    try:
        yield
    finally:
        current = threading.current_thread()
        for thread in threading.enumerate():
            if thread not in threads_before and thread is not current:
                thread.join(timeout=10)
        for logger, keep in zip(loggers, handlers_before, strict=True):
            for handler in list(logger.handlers):
                if handler not in keep:
                    logger.removeHandler(handler)


@pytest.fixture(autouse=True)
def _restore_runner_state() -> Iterator[None]:
    """Apply the process-state guards above around every test."""
    # Inner context exits first: join threads before reaping subprocesses,
    # so no straggler thread can launch a simulation after the reap.
    with preserve_runner_state(), contain_background_activity():
        yield


def toolpack_dict(workspace: Path) -> dict[str, object]:
    """Build a toy-Branin toolpack mapping rooted at ``workspace``.

    Args:
        workspace: Absolute workspace directory (toolpack paths are resolved
            against the CWD, so an absolute path keeps tests CWD-independent).

    Returns:
        The toolpack as a YAML-serializable mapping.
    """
    return {
        "version": 1,
        "workspace": str(workspace),
        "sim_agent": {
            "workspace_subdir": ".",
            # The toolpack loader int()-casts this; 0 polls every loop iteration,
            # which keeps the tiny toy runs fast.
            "poll_interval": 0,
            "default_deck_filename": "branin_deck.json",
            "default_output_filename": "branin_output.json",
        },
        "tools": {
            "setup": "smaug.tools.toy.branin:setup_branin",
            "submit": "smaug.tools.toy.branin:submit_branin_local",
            "job_status": "smaug.tools.toy.branin:check_branin_status",
            "postprocess": "smaug.tools.toy.branin:branin_metric",
            "cancel": "smaug.tools.toy.branin:cancel_branin_local",
        },
    }


def run_spec_dict(**overrides: object) -> dict[str, object]:
    """Build a small, fast, deterministic toy run spec.

    Defaults give 3 Sobol trials then 2 BO trials, no artificial simulation
    runtime, a cheap acquisition optimizer, and a fixed Sobol seed.

    Args:
        **overrides: Top-level run-spec keys to replace.

    Returns:
        The run spec as a YAML-serializable mapping.
    """
    spec: dict[str, object] = {
        "goal": "min",
        "total_evals": 5,
        "init_batch_size": 3,
        "max_concurrent_jobs": 2,
        "tick_seconds": 0.05,
        "setup_tool_name": SETUP_TOOL,
        "postprocess_tool_name": "branin_metric",
        "run_prefix": RUN_PREFIX,
        "deck_filename": "branin_deck.json",
        "sim_output_file": "branin_output.json",
        "space": {
            "x1": {"type": "real", "low": -5.0, "high": 10.0},
            "x2": {"type": "real", "low": 0.0, "high": 15.0},
        },
        "setup_args": {"sleep_seconds": 0.0},
        "optimizer": {
            "acquisition": {"num_restarts": 2, "raw_samples": 32, "maxiter": 20},
            "sobol": {"seed": 0},
        },
    }
    spec.update(overrides)
    return spec


# Ways a run spec can lack a usable ``setup_tool_name``. Each must be rejected
# up front; ``str(None)`` once turned an absent key into the string "None".
MISSING_SETUP_TOOL_CASES = ("absent", "null", "empty", "blank")


def spec_missing_setup_tool(case: str) -> dict[str, object]:
    """Build a toy run spec whose ``setup_tool_name`` is unusable.

    Args:
        case: One of :data:`MISSING_SETUP_TOOL_CASES`.

    Returns:
        The run spec mapping.
    """
    spec = run_spec_dict()
    values = {"null": None, "empty": "", "blank": "   "}
    if case == "absent":
        del spec["setup_tool_name"]
    else:
        spec["setup_tool_name"] = values[case]
    return spec


def write_yaml(path: Path, data: object) -> Path:
    """Write ``data`` as YAML to ``path``.

    Args:
        path: Destination file.
        data: YAML-serializable object.

    Returns:
        ``path``, for chaining.
    """
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return path


def find_run_dirs(workspace: Path) -> list[Path]:
    """List run directories under ``workspace``, oldest first.

    Args:
        workspace: The toolpack workspace.

    Returns:
        Paths of ``<workspace>/<prefix>_<setup_tool>/opt-*`` directories.
    """
    pattern = os.path.join(workspace, f"{RUN_PREFIX}_{SETUP_TOOL}", "opt-*")
    return [Path(p) for p in sorted(glob.glob(pattern))]


@dataclass
class ToyConfigs:
    """Paths for one toy configuration in a temporary directory.

    Attributes:
        root: Temporary directory holding the configs and workspace.
        workspace: Toolpack workspace (run directories are created below it).
        toolpack: Path of the toolpack YAML.
        run_spec: Path of the run-spec YAML.
    """

    root: Path
    workspace: Path
    toolpack: Path
    run_spec: Path

    def submit(self, *extra: str) -> int:
        """Run ``smaug submit`` in-process with these configs.

        Args:
            *extra: Additional CLI arguments.

        Returns:
            The command's exit code.
        """
        argv = ["submit", "--toolpack", str(self.toolpack)]
        argv += ["--run-spec", str(self.run_spec), "--status-interval", "0.05"]
        return cli.main(argv + list(extra))

    def only_run_dir(self) -> Path:
        """Return the single run directory, failing if there is not exactly one.

        Returns:
            The run directory path.
        """
        dirs = find_run_dirs(self.workspace)
        assert len(dirs) == 1, f"expected one run dir, found {dirs}"
        return dirs[0]


def make_toy_configs(root: Path, **spec_overrides: object) -> ToyConfigs:
    """Write a toy toolpack and run spec under ``root``.

    Args:
        root: Directory to write into (created if missing).
        **spec_overrides: Passed to :func:`run_spec_dict`.

    Returns:
        The written :class:`ToyConfigs`.
    """
    root.mkdir(parents=True, exist_ok=True)
    workspace = root / "ws"
    return ToyConfigs(
        root=root,
        workspace=workspace,
        toolpack=write_yaml(root / "toolpack.yaml", toolpack_dict(workspace)),
        run_spec=write_yaml(root / "run.yaml", run_spec_dict(**spec_overrides)),
    )


@pytest.fixture
def toy_configs(tmp_path: Path) -> ToyConfigs:
    """Fresh toy configs in a per-test temporary directory."""
    return make_toy_configs(tmp_path)


@pytest.fixture
def make_configs(tmp_path: Path) -> Callable[..., ToyConfigs]:
    """Factory for toy configs with run-spec overrides, in ``tmp_path``.

    Returns:
        A callable ``(subdir="cfg", **spec_overrides) -> ToyConfigs``.
    """

    def _make(subdir: str = "cfg", **spec_overrides: object) -> ToyConfigs:
        return make_toy_configs(tmp_path / subdir, **spec_overrides)

    return _make


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[ToyConfigs, Path]:
    """Run one toy optimization to completion, shared by a test module.

    Read-only tests (status, logs, export, diagnose) reuse this run so the
    optimization itself executes once per module.

    Returns:
        The configs used and the completed run directory.
    """
    configs = make_toy_configs(tmp_path_factory.mktemp("completed_run"))
    # Module scope runs outside the function-level autouse fixture, so guard
    # the process state here too.
    # Inner context exits first: join threads before reaping subprocesses,
    # so no straggler thread can launch a simulation after the reap.
    with preserve_runner_state(), contain_background_activity():
        assert configs.submit() == 0
    return configs, configs.only_run_dir()
