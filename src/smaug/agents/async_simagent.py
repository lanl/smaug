"""Asynchronous simulation agent.

This module defines an AsyncSimAgent class for submitting and monitoring
long-running simulations on HPC systems via SLURM. Simulations are
post-processed as they complete.

Unlike the synchronous SimulationAgentD class, this agent operates
asynchronously: it can submit multiple jobs without waiting for each to
complete, monitor status in parallel, and process results as they become
available.

Design goals:
- Submit multiple simulation jobs without blocking
- Monitor job status efficiently without polling each job sequentially
- Process results as soon as jobs complete
- Support batch submission and monitoring for large parameter sweeps
- Maintain a persistent job registry to track all submitted jobs

Typical workflow:
1) Set up and submit multiple jobs asynchronously
2) Monitor job status in the background
3) Process results as jobs complete
4) Provide status updates and final results to the user
"""

import os
import asyncio
import threading
import json
import time
import math
import logging
import shutil
import subprocess

# Using modern type hints (Python 3.10+)
from dataclasses import dataclass, field
from enum import Enum

# Import shared validation utilities
from smaug.agents.utils import (
    _ensure_tool_has_required_args,
    _ensure_decorated,
    _field_list_from_args_schema,
)


class JobStatus(Enum):
    """Enum representing possible job statuses."""

    PENDING = "PENDING"  # Job is queued but not yet running
    RUNNING = "RUNNING"  # Job is currently running
    COMPLETED = "COMPLETED"  # Job completed successfully
    FAILED = "FAILED"  # Generic / unclassified failure
    SETUP_FAIL = "SETUP_FAIL"  # Setup tool failed
    SUBMIT_FAIL = "SUBMIT_FAIL"  # Submit tool failed
    SIMULATION_FAIL = "SIMULATION_FAIL"  # Status tool reported the sim failed
    METRIC_FAIL = "METRIC_FAIL"  # Postprocess failed / non-finite metric
    CANCELLED = "CANCELLED"  # Job was cancelled
    UNKNOWN = "UNKNOWN"  # Job status could not be determined

    def is_failure(self) -> bool:
        """True if this status represents any kind of failure."""
        return self in FAILURE_STATUSES

    def is_terminal(self) -> bool:
        """True if this status is terminal (no further transitions expected)."""
        return self in TERMINAL_STATUSES


# Grouping sets used by terminal-state logic so that every failure kind is
# treated exactly like the generic FAILED status.
FAILURE_STATUSES = frozenset(
    {
        JobStatus.FAILED,
        JobStatus.SETUP_FAIL,
        JobStatus.SUBMIT_FAIL,
        JobStatus.SIMULATION_FAIL,
        JobStatus.METRIC_FAIL,
    }
)
TERMINAL_STATUSES = frozenset(
    {JobStatus.COMPLETED, JobStatus.CANCELLED} | set(FAILURE_STATUSES)
)

# Attribute set on the console handler AsyncSimAgent attaches to its logger, so
# repeated construction can tell whether SMAUG's handler is already present.
_SMAUG_HANDLER_ATTR = "_smaug_handler"


@dataclass
class JobInfo:
    """Information about a submitted job."""

    job_id: str
    status: JobStatus = JobStatus.PENDING
    setup_tool_name: str = ""
    submit_time: float = field(default_factory=time.time)
    start_time: float | None = None
    end_time: float | None = None
    run_dir: str = ""
    deck_filename: str = ""
    sim_output_file: str = ""
    params: dict[str, object] = field(default_factory=dict)
    postprocess_tool_name: str | None = None
    exit_code: int | None = None
    metric_value: float | None = None
    error_message: str | None = None
    # Records *why* a job was cancelled so that resume logic can distinguish
    # between an orchestrator-driven walltime cancellation (which should be
    # resubmitted to continue the campaign) and a user-initiated stop (which
    # should NOT be silently relaunched). Common values:
    #   "user"                 -> explicit `smaug stop --cancel-sim-jobs`
    #   "orchestrator_walltime"-> signal-driven shutdown (SIGUSR1/SIGTERM/SIGINT)
    #   None                   -> not cancelled, or legacy/externally-observed
    #                             cancellation from an older registry.
    cancel_reason: str | None = None


class AsyncSimAgent:
    """Asynchronous simulation agent for SLURM job management.

    This agent can submit multiple jobs to SLURM without waiting for completion,
    monitor job status in parallel, and process results as they become
    available.

    Args:
        workspace: Directory where decks/results are written.
        setup_tool: Tool that builds and returns an input deck (required).
        submit_tool: Tool that submits jobs to SLURM (required).
        job_status_tool: Tool that queries SLURM for a job's state (required).
        postprocess_tool: Tool to analyze outputs (optional).
        cancel_tool: Tool that cancels a scheduler job by ``job_id`` (optional).
            When omitted, cancellation falls back to a built-in SLURM
            ``scancel`` call if ``scancel`` is discoverable on PATH; otherwise
            cancellation is local-only.
        poll_interval: How often to check job status (in seconds).
        max_concurrent_jobs: Maximum number of jobs to run concurrently.
        system_prompt: Optional system instructions (uses defaults if omitted).
    """

    def __init__(
        self,
        setup_tool: object,
        submit_tool: object,
        job_status_tool: object,
        workspace: str = "./workdir_async",
        postprocess_tool: object | None = None,
        cancel_tool: object | None = None,
        default_run_dirname: str = "run_async",
        default_deck_filename: str = "input.in",
        default_output_filename: str = "sim.output",
        poll_interval: int = 60,
        max_concurrent_jobs: int = 10,
        job_registry_path: str | None = None,
    ) -> None:
        """Initialize the AsyncSimAgent.

        Note: Programmatic API only. This constructor is not invocable by a
        prompt-driven LLM agent.

        Args:
            workspace: Directory where run directories and decks are written
            setup_tool: Decorated tool that builds an input deck
            submit_tool: Decorated tool that submits jobs to SLURM
            job_status_tool: Decorated tool used by :meth:`check_job_status` to query
                the scheduler for a specific job's state.
            postprocess_tool: Optional decorated tool to analyze outputs
            cancel_tool: Optional decorated tool that cancels a running
                scheduler job. Its ``args_schema`` must declare ``job_id``.
                ``job_id`` alone is sufficient for SLURM (``scancel <job_id>``).
                Other environments may need more context: a frontend (no
                scheduler) run needs a PID/process handle (and likely
                ``PATH_TO_OUTPUT``), and an alternate scheduler such as Flux
                (``flux job cancel <id>``) may key off a different id form. A
                cancel tool MAY therefore additionally declare
                ``PATH_TO_OUTPUT`` / ``SIM_OUTPUT_FILE``; when present in the
                schema they are passed opportunistically. When ``cancel_tool``
                is ``None``, :meth:`cancel_job` falls back to a built-in
                ``scancel`` call (SLURM only), or local-only bookkeeping if
                ``scancel`` is not on PATH.
            default_run_dirname: Default run directory name when none is
                specified
            default_deck_filename: Default input deck filename
            default_output_filename: Default simulation output filename
            poll_interval: How often to check job status (in seconds)
            max_concurrent_jobs: Maximum number of jobs to run concurrently
            job_registry_path: Path to store job registry (defaults to
                workspace/job_registry.json)
        """
        # High-level init steps:
        # 1) Prepare dirs and defaults
        # 2) Validate and index tools
        # 3) Load registry and configure logging
        self.workspace = os.path.abspath(workspace)
        os.makedirs(self.workspace, exist_ok=True)
        self.default_run_dirname = default_run_dirname
        self.default_deck_filename = default_deck_filename
        self.default_output_filename = default_output_filename
        self.poll_interval = poll_interval
        self.max_concurrent_jobs = max_concurrent_jobs

        # Set up job registry path
        self.job_registry_path = job_registry_path or os.path.join(
            workspace, "job_registry.json"
        )
        # Track the mtime of the last-loaded registry to make reloads idempotent
        self._registry_mtime: float | None = None

        # Initialize job tracking
        self._active_jobs: dict[str, JobInfo] = {}
        self._completed_jobs: dict[str, JobInfo] = {}
        self._job_monitor_task = None
        # Guards concurrent submissions: serializes registry mutations/writes and
        # the (idempotent) job-monitor start so overlapping submit_job() calls
        # (e.g. from AsyncSimOptAgent's concurrent batch submission) cannot
        # corrupt the registry file or start multiple monitor tasks. Lazily
        # created on first use because the event loop may not exist at __init__
        # time (see _get_registry_lock).
        self._registry_lock: asyncio.Lock | None = None
        # Guards the job maps and status transitions *across threads*. The stop
        # path (cancel_all_jobs -> cancel_job) runs on the runner's main thread
        # while the job monitor runs on the orchestration thread's event loop;
        # an asyncio.Lock cannot coordinate those. Held only for short in-memory
        # steps, never across a tool call or an await. Reentrant so a locked
        # section may call helpers (e.g. get_job_info) that also take it.
        self._state_lock = threading.RLock()

        # Setup tool
        # - Validate the provided setup tool is @tool-decorated so it exposes
        #   .invoke and (optionally) .args_schema like a LangChain tool.
        # - Enforce required arg names for the setup tool:
        #   PATH_TO_DECK (directory) and DECK_FILE (filename). These names are
        #   relied on later when wiring calls from the Python API.
        _ensure_decorated("setup_tool", setup_tool)
        _ensure_tool_has_required_args(
            "setup_tool", setup_tool, ["PATH_TO_DECK", "DECK_FILE"]
        )
        self._setup_tool = setup_tool
        self._setup_name = getattr(
            setup_tool, "name", getattr(setup_tool, "__name__", "setup_tool")
        )
        # Keep a single-entry registry so callers that key tools by name
        # (e.g. serialization / resume) continue to work.
        self._setup_registry: dict[str, object] = {self._setup_name: setup_tool}

        # Submit tool
        # - Validate decoration and required args (PATH_TO_DECK, DECK_FILE).
        # - Some submit tools optionally accept SIM_OUTPUT_FILE. We do not
        #   require it here; instead we detect its presence dynamically via
        #   args_schema when preparing submit kwargs (see below in wrappers).
        self._submit = submit_tool
        _ensure_decorated("submit_tool", self._submit)
        _ensure_tool_has_required_args(
            "submit_tool", self._submit, ["PATH_TO_DECK", "DECK_FILE"]
        )
        self._submit_name = getattr(
            self._submit, "name", getattr(self._submit, "__name__", "submit_tool")
        )

        # Job status tool (required)
        # - This tool is the explicit hook for querying the scheduler (e.g., squeue,
        #   sacct) for a specific job_id.
        # - We require it to declare the standard fields used by check_job_status.
        self._job_status_tool = job_status_tool
        _ensure_decorated("job_status_tool", self._job_status_tool)
        _ensure_tool_has_required_args(
            "job_status_tool",
            self._job_status_tool,
            ["PATH_TO_OUTPUT", "SIM_OUTPUT_FILE", "job_id"],
        )
        self._job_status_tool_name = getattr(
            self._job_status_tool,
            "name",
            getattr(self._job_status_tool, "__name__", "job_status_tool"),
        )

        # Postprocess tool
        # - Validate decoration and enforce standard arg names:
        #   PATH_TO_OUTPUT and SIM_OUTPUT_FILE.
        # - Optional: a run may have no postprocess tool.
        # - Keep a single-entry registry by name so serialization / resume
        #   paths that reference postprocess_tool_name keep working.
        if postprocess_tool is None:
            self._postprocess_tool = None
            self._postprocess_name = None
            self._post_registry: dict[str, object] = {}
        else:
            _ensure_decorated("postprocess_tool", postprocess_tool)
            _ensure_tool_has_required_args(
                "postprocess_tool",
                postprocess_tool,
                ["PATH_TO_OUTPUT", "SIM_OUTPUT_FILE"],
            )
            self._postprocess_tool = postprocess_tool
            self._postprocess_name = getattr(
                postprocess_tool,
                "name",
                getattr(postprocess_tool, "__name__", "postprocess_tool"),
            )
            self._post_registry = {self._postprocess_name: postprocess_tool}

        # Cancel tool (optional)
        # - Used by :meth:`cancel_job` to terminate a scheduler job.
        # - Only required argument is ``job_id`` (sufficient for SLURM's
        #   ``scancel``). See the constructor docstring for the frontend/Flux
        #   caveats motivating the opportunistic optional-arg passing below.
        # - When omitted, :meth:`cancel_job` falls back to a built-in
        #   ``scancel`` call (or local-only bookkeeping if ``scancel`` is not
        #   discoverable on PATH), so SLURM users get working cancellation with
        #   zero extra tooling and non-SLURM users are unaffected.
        if cancel_tool is None:
            self._cancel_tool = None
            self._cancel_name = None
        else:
            _ensure_decorated("cancel_tool", cancel_tool)
            _ensure_tool_has_required_args("cancel_tool", cancel_tool, ["job_id"])
            self._cancel_tool = cancel_tool
            self._cancel_name = getattr(
                cancel_tool,
                "name",
                getattr(cancel_tool, "__name__", "cancel_tool"),
            )

        # Load existing job registry if available
        self._load_job_registry()

        # Logger setup. The "AsyncSimAgent" logger is process-global, so attach
        # SMAUG's console handler only once: adding one per instance printed
        # every record once per agent ever created, and left handlers bound to
        # stale (e.g. closed) streams. The marker attribute identifies our
        # handler, so handlers configured by the application are left alone.
        self.logger = logging.getLogger("AsyncSimAgent")
        if not any(getattr(h, _SMAUG_HANDLER_ATTR, False) for h in self.logger.handlers):
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            setattr(handler, _SMAUG_HANDLER_ATTR, True)
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def get_tool_registry(self) -> dict[str, dict[str, object]]:
        """Return registries of available tools grouped by role.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.

        Returns a dict with keys 'setup', 'submit', 'postprocess' mapping
        names to tools.
        """
        return {
            "setup": dict(self._setup_registry),
            "submit": {self._submit_name: self._submit},
            "job_status": {self._job_status_tool_name: self._job_status_tool},
            "postprocess": dict(self._post_registry),
            # The 'cancel' group is empty when no cancel tool was supplied
            # (built-in scancel fallback is used instead at cancel time).
            "cancel": (
                {self._cancel_name: self._cancel_tool}
                if self._cancel_tool is not None
                else {}
            ),
        }

    def _load_job_registry(self) -> None:
        """Load job registry from disk if it exists.

        Note: Internal programmatic API; not invocable by a prompt-based LLM
        agent.

        Populates self._active_jobs and self._completed_jobs from a JSON
        registry if present. Silently ignores malformed entries but logs
        warnings.
        """
        try:
            if not self.job_registry_path:
                return
            if not os.path.exists(self.job_registry_path):
                return

            # Check file modification time to avoid needless reloading when the
            # registry file has not changed since the last load.
            try:
                mtime = os.path.getmtime(self.job_registry_path)
            except Exception:
                mtime = None
            if (
                hasattr(self, "_registry_mtime")
                and self._registry_mtime is not None
                and mtime is not None
                and mtime == self._registry_mtime
            ):
                # Nothing changed since last load
                return

            with open(self.job_registry_path, encoding="utf-8") as f:
                data = json.load(f)

            def _parse_jobs(node: object) -> dict[str, JobInfo]:
                jobs: dict[str, JobInfo] = {}
                if isinstance(node, dict):
                    items = node.items()
                elif isinstance(node, list):  # tolerate legacy list format
                    items = [
                        (str(j.get("job_id", i)), j)
                        for i, j in enumerate(node)
                        if isinstance(j, dict)
                    ]
                else:
                    return jobs

                for jid, j in items:
                    if not isinstance(j, dict):
                        continue
                    try:
                        status_raw = str(j.get("status", "UNKNOWN")).upper()
                        if status_raw in JobStatus.__members__:
                            status = JobStatus[status_raw]
                        else:
                            status = JobStatus.UNKNOWN

                        if isinstance(j.get("params", {}), dict):
                            jstat_params = j.get("params", {})
                        else:
                            jstat_params = {}

                        ji = JobInfo(
                            job_id=str(j.get("job_id", jid)),
                            status=status,
                            setup_tool_name=str(j.get("setup_tool_name", "")),
                            submit_time=float(j.get("submit_time", time.time())),
                            start_time=j.get("start_time"),
                            end_time=j.get("end_time"),
                            run_dir=str(j.get("run_dir", "")),
                            deck_filename=str(j.get("deck_filename", "")),
                            sim_output_file=str(j.get("sim_output_file", "")),
                            params=jstat_params,
                            postprocess_tool_name=j.get("postprocess_tool_name"),
                            exit_code=j.get("exit_code"),
                            metric_value=j.get("metric_value"),
                            error_message=j.get("error_message"),
                            # Backward compatible: older registries have no
                            # "cancel_reason" key, so default to None.
                            cancel_reason=j.get("cancel_reason"),
                        )
                        jobs[ji.job_id] = ji
                    except Exception as e:
                        logging.getLogger("AsyncSimAgent").warning(
                            f"Failed to parse job entry {jid}: {e}"
                        )
                return jobs

            if isinstance(data, dict):
                self._active_jobs = _parse_jobs(data.get("active_jobs", {}))
                self._completed_jobs = _parse_jobs(data.get("completed_jobs", {}))
            else:
                self._active_jobs = {}
                self._completed_jobs = {}

            # Remember the mtime we last loaded so repeated calls are cheap
            try:
                self._registry_mtime = mtime
            except Exception:
                # Best effort; ignore if we cannot set this
                self._registry_mtime = None

        except Exception as e:
            logging.getLogger("AsyncSimAgent").warning(
                f"Failed to load job registry '{self.job_registry_path}': {e}"
            )

    def reload_registry(self, job_registry_path: str) -> None:
        """Reload job registry from a new path.

        Public convenience method for pointing this agent at an existing
        job_registry.json and populating in-memory state from it. This is
        safe to call multiple times; it will replace the in-memory active
        and completed job maps with the contents of the provided registry.

        Args:
            job_registry_path: Path to a job_registry.json file on disk.
        """
        # Update the path and attempt to load. Use the module logger if
        # instance logger isn't available yet.
        self.job_registry_path = job_registry_path
        logger = getattr(self, "logger", logging.getLogger("AsyncSimAgent"))
        logger.info(f"Reloading job registry from '{job_registry_path}'")
        # Delegate to the internal loader which is idempotent and handles
        # malformed files gracefully.
        self._load_job_registry()

    def _save_job_registry(self) -> None:
        """Save job registry to disk.

        Note: Internal programmatic API; not invocable by a prompt-based LLM
        agent.

        Writes both active and completed jobs into a JSON file for
        persistence.
        """
        try:

            def _ji_to_dict(ji: JobInfo) -> dict[str, object]:
                return {
                    "job_id": ji.job_id,
                    "status": ji.status.value,
                    "setup_tool_name": ji.setup_tool_name,
                    "submit_time": ji.submit_time,
                    "start_time": ji.start_time,
                    "end_time": ji.end_time,
                    "run_dir": ji.run_dir,
                    "deck_filename": ji.deck_filename,
                    "sim_output_file": ji.sim_output_file,
                    "params": ji.params,
                    "postprocess_tool_name": ji.postprocess_tool_name,
                    "exit_code": ji.exit_code,
                    "metric_value": ji.metric_value,
                    "error_message": ji.error_message,
                    # Persist the cancellation reason so resume can gate
                    # auto-resubmit on it (see AsyncSimOptAgent resume logic).
                    "cancel_reason": ji.cancel_reason,
                }

            # Snapshot *and* write under the state lock: another thread may be
            # inserting or moving jobs, and two unsynchronized writers could
            # interleave into a corrupt file. The write is small and fast.
            with self._state_lock:
                data = {
                    "version": 1,
                    "workspace": os.path.abspath(self.workspace),
                    "timestamp": time.time(),
                    "active_jobs": {
                        jid: _ji_to_dict(ji) for jid, ji in self._active_jobs.items()
                    },
                    "completed_jobs": {
                        jid: _ji_to_dict(ji) for jid, ji in self._completed_jobs.items()
                    },
                }
                with open(self.job_registry_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)

        except Exception as e:
            logging.getLogger("AsyncSimAgent").warning(
                f"Failed to save job registry '{self.job_registry_path}': {e}"
            )

    def _jobinfo_to_dict(self, ji: JobInfo) -> dict[str, object]:
        """Serialize JobInfo to a JSON-friendly dict.

        Note: Programmatic helper; not invocable by a prompt-based LLM
        agent.
        """
        return {
            "job_id": ji.job_id,
            "status": ji.status.value,
            "setup_tool_name": ji.setup_tool_name,
            "submit_time": ji.submit_time,
            "start_time": ji.start_time,
            "end_time": ji.end_time,
            "run_dir": ji.run_dir,
            "deck_filename": ji.deck_filename,
            "sim_output_file": ji.sim_output_file,
            "params": ji.params,
            "postprocess_tool_name": ji.postprocess_tool_name,
            "exit_code": ji.exit_code,
            "metric_value": ji.metric_value,
            "error_message": ji.error_message,
            # Persist the cancellation reason (see JobInfo.cancel_reason).
            "cancel_reason": ji.cancel_reason,
        }

    def _get_registry_lock(self) -> asyncio.Lock:
        """Return the registry lock, creating it lazily on first use.

        The lock cannot always be created in ``__init__`` because there may be
        no running event loop at construction time. It is created on first
        access, which always occurs from within a coroutine (and thus a running
        loop) via :meth:`submit_job`.

        Returns:
            The :class:`asyncio.Lock` guarding registry mutations and monitor
            start.
        """
        if self._registry_lock is None:
            self._registry_lock = asyncio.Lock()
        return self._registry_lock

    async def setup_job(
        self,
        setup_tool_name: str,
        params: dict[str, object],
        run_dir: str | None = None,
        deck_filename: str | None = None,
        setup_args: dict[str, object] | None = None,
    ) -> str:
        """Set up a simulation job asynchronously.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.

        Args:
            setup_tool_name: Name of the setup tool to use
            params: Parameters to pass to the setup tool
            run_dir: Directory for this run (relative to workspace)
            deck_filename: Filename for the deck
            setup_args: Optional dictionary of non-required arguments to the setup tool.

        Returns:
            Path to the created deck
        """
        # Resolve setup tool
        if setup_tool_name not in self._setup_registry:
            raise ValueError(f"Unknown setup tool: {setup_tool_name}")
        setup_tool = self._setup_registry[setup_tool_name]

        # Resolve run directory
        if run_dir is None:
            run_dir = self.default_run_dirname

        # Make absolute path if relative
        workspace_abs = os.path.abspath(self.workspace)
        if not os.path.isabs(run_dir):
            abs_run_dir = os.path.abspath(os.path.join(workspace_abs, run_dir))
        else:
            # Verify absolute path is within workspace
            if not os.path.commonpath([workspace_abs, run_dir]).startswith(
                workspace_abs
            ):
                raise ValueError(
                    f"Run directory '{run_dir}' must be within "
                    f"workspace '{workspace_abs}'"
                )
            abs_run_dir = os.path.abspath(run_dir)

        # Ensure directory exists
        os.makedirs(abs_run_dir, exist_ok=True)

        # Resolve deck filename
        if deck_filename is None:
            deck_filename = self.default_deck_filename

        # Prepare parameters
        setup_params = params.copy()
        setup_params["PATH_TO_DECK"] = abs_run_dir
        setup_params["DECK_FILE"] = deck_filename

        # If setup_args contains additional parameters that should be passed to setup,
        # merge them into setup_params
        if setup_args and isinstance(setup_args, dict):
            for k, v in setup_args.items():
                if k not in setup_params:  # Don't override explicit params
                    setup_params[k] = v

        # Call setup tool. The tool's .invoke() is synchronous and may block for
        # a long time (e.g. 1-2 minutes to render an input deck). Offload it to a
        # worker thread so it does not stall the event loop and so concurrent
        # submissions (via asyncio.gather) can truly overlap.
        deck_path = await asyncio.to_thread(setup_tool.invoke, setup_params)

        self.logger.info(f"Set up job in {abs_run_dir} with {deck_filename}")
        return deck_path

    async def submit_job(
        self,
        setup_tool_name: str,
        params: dict[str, object],
        *,
        run_dir: str | None = None,
        deck_filename: str | None = None,
        sim_output_file: str = "sim.output",
        postprocess_tool_name: str | None = None,
        setup_args: dict[str, object] | None = None,
        submit_args: dict[str, object] | None = None,
        check_status_args: dict[str, object] | None = None,
        post_args: dict[str, object] | None = None,
    ) -> str:
        """Set up and submit a job asynchronously.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.

        Args:
            setup_tool_name: Name of the setup tool to use
            params: Parameters to pass to the setup tool
            run_dir: Directory for this run (relative to workspace)
            deck_filename: Filename for the deck
            sim_output_file: Output filename produced by the simulator
            postprocess_tool_name: Name of post-processing tool to use upon
                completion
            setup_args: Optional explicit kwargs for the setup tool
            submit_args: Optional explicit kwargs for the submit tool
            check_status_args: Optional explicit kwargs for the status-check tool
            post_args: Optional explicit kwargs for the post-processing tool

        Returns:
            jobID: Numeric job identifier

        Raises:
            Exception: If setup or submission fails. A JobInfo record with
                status=FAILED will be created in the registry before re-raising.
        """
        # Resolve run directory early so we can record it even if setup fails
        if run_dir is None:
            run_dir = self.default_run_dirname

        workspace_abs = os.path.abspath(self.workspace)
        if not os.path.isabs(run_dir):
            abs_run_dir = os.path.abspath(os.path.join(workspace_abs, run_dir))
        else:
            if not os.path.commonpath([workspace_abs, run_dir]).startswith(
                workspace_abs
            ):
                raise ValueError(
                    f"Run directory '{run_dir}' must be within "
                    f"workspace '{workspace_abs}'"
                )
            abs_run_dir = os.path.abspath(run_dir)

        # Resolve deck filename
        if deck_filename is None:
            deck_filename = self.default_deck_filename

        # Generate a synthetic job_id for setup/submit failures
        # Use timestamp + counter to ensure uniqueness
        synthetic_job_id = f"setup_failed_{int(time.time() * 1000)}"

        try:
            # First set up the job
            deck_path = await self.setup_job(
                setup_tool_name=setup_tool_name,
                params=params,
                run_dir=run_dir,
                deck_filename=deck_filename,
                setup_args=setup_args,
            )

            # Get the absolute run directory and deck filename
            abs_run_dir = os.path.dirname(deck_path)
            deck_filename = os.path.basename(deck_path)

        except Exception as setup_error:
            # Setup failed - record this in the registry
            self.logger.error(
                f"Setup failed for {setup_tool_name} in {abs_run_dir}: {setup_error}"
            )

            # Create a job info record for the failed setup
            job_info = JobInfo(
                job_id=synthetic_job_id,
                status=JobStatus.SETUP_FAIL,
                setup_tool_name=setup_tool_name,
                run_dir=abs_run_dir,
                deck_filename=deck_filename,
                sim_output_file=sim_output_file,
                params=params,
                postprocess_tool_name=postprocess_tool_name,
                error_message=f"Setup failed: {str(setup_error)}",
                end_time=time.time(),
            )

            # Add directly to completed jobs (it's already terminal)
            with self._state_lock:
                self._completed_jobs[synthetic_job_id] = job_info

            # Save job registry to persist the failure. Guard the write so
            # concurrent submissions cannot corrupt the registry file.
            async with self._get_registry_lock():
                self._save_job_registry()

            # Attach the specific failure status to the exception so callers
            # (e.g. AsyncSimOptAgent._submit_one) can classify it without racing
            # on a shared failure list under concurrent submission.
            setup_error.smaug_job_status = JobStatus.SETUP_FAIL

            # Re-raise the exception so the optimizer knows submission failed
            raise

        # Prepare submit arguments
        submit_kwargs = {
            "PATH_TO_DECK": abs_run_dir,
            "DECK_FILE": deck_filename,
        }

        # Add SIM_OUTPUT_FILE if supported by the submit tool.
        # We detect support via args_schema to avoid passing unknown kwargs.
        if hasattr(self._submit, "args_schema"):
            fields = _field_list_from_args_schema(getattr(self._submit, "args_schema"))
            field_names = {field[0] for field in fields}
            if "SIM_OUTPUT_FILE" in field_names:
                submit_kwargs["SIM_OUTPUT_FILE"] = sim_output_file

        # Add any explicit overrides
        if submit_args:
            submit_kwargs.update(submit_args)

        try:
            # Submit the job. Like setup, the submit tool's .invoke() is
            # synchronous and may block (e.g. staging + sbatch). Offload it to a
            # worker thread so the event loop stays responsive and concurrent
            # batch submissions can overlap.
            job_id = await asyncio.to_thread(self._submit.invoke, submit_kwargs)

        except Exception as submit_error:
            # Submit failed (after successful setup) - record this too
            self.logger.error(
                f"Submit failed for {setup_tool_name} in {abs_run_dir}: {submit_error}"
            )

            job_info = JobInfo(
                job_id=synthetic_job_id,
                status=JobStatus.SUBMIT_FAIL,
                setup_tool_name=setup_tool_name,
                run_dir=abs_run_dir,
                deck_filename=deck_filename,
                sim_output_file=sim_output_file,
                params=params,
                postprocess_tool_name=postprocess_tool_name,
                error_message=f"Submit failed: {str(submit_error)}",
                end_time=time.time(),
            )

            with self._state_lock:
                self._completed_jobs[synthetic_job_id] = job_info
            async with self._get_registry_lock():
                self._save_job_registry()

            # Attach the specific failure status (distinct from SETUP_FAIL) so
            # callers can classify without racing on a shared failure list.
            submit_error.smaug_job_status = JobStatus.SUBMIT_FAIL

            raise

        # Ensure the job_id used in registries is a string, even though 'submit_tool'
        # should always return a string.
        job_id_str = str(job_id)

        # Create job info record
        job_info = JobInfo(
            job_id=job_id_str,
            status=JobStatus.PENDING,
            setup_tool_name=setup_tool_name,
            run_dir=abs_run_dir,
            deck_filename=deck_filename,
            sim_output_file=sim_output_file,
            params=params,
            postprocess_tool_name=postprocess_tool_name,
        )

        # Add to active jobs, persist the registry, and (idempotently) start the
        # job monitor under the registry lock. Holding the lock across these
        # steps serializes registry writes and guarantees exactly one monitor
        # task is started even when many submit_job() calls run concurrently.
        # NOTE: We ensure the keys to the registry are strings to agree with the
        # run.Trials.job_id object type used in AsyncSimOptAgent.
        async with self._get_registry_lock():
            with self._state_lock:
                self._active_jobs[job_id_str] = job_info

            # Save job registry
            self._save_job_registry()

            # Start job monitor if not already running
            if self._job_monitor_task is None or self._job_monitor_task.done():
                await self.start_job_monitor(
                    check_status_args,
                    post_args,
                )

        self.logger.info(f"Submitted job {job_id_str} in {abs_run_dir}")

        return job_id_str

    async def check_job_status(
        self,
        job_id: str,
        check_status_args: dict[str, object] | None = None,
    ) -> JobStatus:
        """Check the status of a job asynchronously.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.

        Args:
            job_id: ID of the job to check
            check_status_args: Additional kwargs for the check_status_tool

        Returns:
            Current status of the job
        """
        # Check if job is in our registry
        job_info = self.get_job_info(job_id)
        if job_info is None:
            self.logger.warning(f"Job {job_id} not found in registry")
            return JobStatus.UNKNOWN

        # If job is already in a terminal state, return that status
        if job_info.status.is_terminal():
            return job_info.status

        # Prepare parameters
        check_params = {}
        check_params["PATH_TO_OUTPUT"] = job_info.run_dir
        check_params["SIM_OUTPUT_FILE"] = job_info.sim_output_file
        check_params["job_id"] = job_id

        # If check_status_args contains additional parameters that should be passed
        # from YAML, merge them into check_params
        if check_status_args and isinstance(check_status_args, dict):
            for k, v in check_status_args.items():
                if k not in check_params:
                    check_params[k] = v

        # Query the scheduler via the explicitly configured job-status tool.
        # This avoids relying on name-based heuristics over the postprocess tool.
        try:
            result = self._job_status_tool.invoke(check_params)

            # Parse the result to determine status
            if isinstance(result, dict) and "status" in result:
                status_str = result["status"].upper()
                try:
                    new_status = JobStatus[status_str]
                    # The status tool reports a generic "FAILED" when the
                    # simulation itself did not complete successfully. Record
                    # the specific SIMULATION_FAIL cause in our registry.
                    if new_status == JobStatus.FAILED:
                        new_status = JobStatus.SIMULATION_FAIL
                    with self._state_lock:
                        # The tool call above ran without the lock, so another
                        # thread may have finished this job meanwhile (e.g.
                        # cancel_job marking it CANCELLED, then killing it so the
                        # tool saw a dead process). Never overwrite a terminal
                        # status: keep the one already recorded.
                        if job_info.status.is_terminal():
                            return job_info.status
                        # Update job info
                        job_info.status = new_status
                        if (
                            new_status == JobStatus.RUNNING
                            and job_info.start_time is None
                        ):
                            job_info.start_time = time.time()
                        elif new_status.is_terminal():
                            job_info.end_time = time.time()
                            if "exit_code" in result:
                                job_info.exit_code = result["exit_code"]
                    return new_status
                except KeyError:
                    self.logger.warning(f"Unknown job status: {status_str}")
                    return job_info.status
            else:
                self.logger.warning(f"Unexpected status result format: {result}")
                return job_info.status
        except Exception as e:
            self.logger.error(f"Error checking job status: {e}")
            return job_info.status

    async def postprocess_job(
        self,
        job_id: str,
        post_args: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Post-process a completed job.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.

        Args:
            job_id: ID of the job to post-process
            post_args: Additional kwargs from YAML for post_tool

        Returns:
            Dictionary containing post-processing results
        """
        # Check if job exists
        job_info = self.get_job_info(job_id)
        if job_info is None:
            raise ValueError(f"Job {job_id} not found")

        # If job is not completed, wait for it
        if job_info.status != JobStatus.COMPLETED:
            self.logger.info(f"Job {job_id} is not completed, waiting...")
            status_dict = await self.wait_for_jobs([job_id])
            if status_dict[job_id] != JobStatus.COMPLETED:
                raise ValueError(
                    f"Job {job_id} did not complete successfully: {status_dict[job_id]}"
                )

        # Select the single configured post-processing tool. If a specific
        # postprocess_tool_name was recorded on the job (e.g. from a resumed
        # run), validate it matches the configured tool.
        if self._postprocess_tool is None:
            return {"error": "No post-processing tool available"}

        if (
            job_info.postprocess_tool_name
            and job_info.postprocess_tool_name != self._postprocess_name
        ):
            raise ValueError(
                f"Unknown postprocess tool: {job_info.postprocess_tool_name}"
            )

        postprocess_tool = self._postprocess_tool

        # Call the post-processing tool and enforce a strict metric schema.
        # For integration with AsyncSimOptAgent, postprocess tools must return:
        #   {"metric": <numeric>, ...}
        kwargs = {
            "PATH_TO_OUTPUT": job_info.run_dir,
            "SIM_OUTPUT_FILE": job_info.sim_output_file,
        }

        # Add any explicit overrides.
        if post_args:
            kwargs.update(post_args)

        # Probe args_schema to see if the tool supports optional knobs like
        # analysis_type or return_numeric; only pass them when declared.
        if hasattr(postprocess_tool, "args_schema"):
            fields = _field_list_from_args_schema(
                getattr(postprocess_tool, "args_schema")
            )
            field_names = {field[0] for field in fields}
            if "analysis_type" in field_names:
                kwargs["analysis_type"] = "detailed"  # Default to detailed analysis
            if "return_numeric" in field_names:
                kwargs["return_numeric"] = True  # Hint: return a scalar metric

        # Always invoke the tool, even when it declares no args_schema.
        result = postprocess_tool.invoke(kwargs)
        if not isinstance(result, dict) or (
            "metric" not in result or not isinstance(result["metric"], (int, float))
        ):
            raise ValueError("Postprocess returned no numeric 'metric'")

        metric_val = float(result["metric"])
        # Reject non-finite metrics: the Bayesian optimization GP cannot use
        # NaN or Inf. These are classified as METRIC_FAIL by the caller.
        if math.isnan(metric_val) or math.isinf(metric_val):
            raise ValueError(f"Metric non-finite: metric={metric_val}")

        result["metric"] = metric_val
        job_info.metric_value = metric_val

        # Add job info to the returned payload for convenience.
        result["job_id"] = job_id
        result["status"] = job_info.status.value
        result["run_dir"] = job_info.run_dir

        # Persist updated metric value.
        self._save_job_registry()

        return result

    async def start_job_monitor(
        self,
        check_status_args: dict[str, object] | None = None,
        post_args: dict[str, object] | None = None,
    ) -> None:
        """Start the background job monitoring task.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.
        """
        # Start a monitor unless one is already running on *this* event loop.
        # A task owned by another loop counts as not running: it can never be
        # awaited here, and its loop may be shutting down. This happens on
        # resume, where resubmitted jobs start a monitor inside resume_main's
        # asyncio.run(), which then cancels it after orchestration has moved to
        # its own loop in a background thread. Without this check that thread
        # saw the doomed task as "running", started no monitor, and the
        # resubmitted jobs were never polled (the resumed run hung).
        task = self._job_monitor_task
        if (
            task is None
            or task.done()
            or task.get_loop() is not asyncio.get_running_loop()
        ):
            self._job_monitor_task = asyncio.create_task(
                self._monitor_jobs(check_status_args, post_args)
            )
            self.logger.info("Job monitor started")

    async def stop_job_monitor(self) -> None:
        """Stop the background job monitoring task.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.
        """
        if self._job_monitor_task and not self._job_monitor_task.done():
            self._job_monitor_task.cancel()
            try:
                await self._job_monitor_task
            except asyncio.CancelledError:
                pass
            self._job_monitor_task = None
            self.logger.info("Job monitor stopped")

    async def _monitor_jobs(
        self,
        check_status_args: dict[str, object] | None = None,
        post_args: dict[str, object] | None = None,
    ) -> None:
        """Background task to monitor job status and process completed jobs.

        Note: Internal coroutine used by the job monitor; not LLM-invocable.
        """
        self.logger.info("Job monitor started")
        try:
            while True:
                # Check all active jobs. Snapshot the ids under the state lock
                # and re-fetch each job: cancel_job (on another thread) may move
                # a job to the completed map at any point.
                for job_id in self.list_active_jobs():
                    with self._state_lock:
                        job_info = self._active_jobs.get(job_id)
                    if job_info is None:
                        continue

                    # Check job status
                    status = await self.check_job_status(job_id, check_status_args)

                    # If job is complete, process it
                    if status.is_terminal():
                        # Post-processing:
                        # - Only run if job completed successfully and a preferred
                        #   postprocess tool was provided.
                        # - Runs in-band inside the monitor loop; keep tools fast.
                        # - Any metric extracted is recorded on JobInfo.metric_value.
                        if (
                            status == JobStatus.COMPLETED
                            and job_info.postprocess_tool_name
                        ):
                            try:
                                result = await self.postprocess_job(
                                    job_id,
                                    post_args=post_args,
                                )
                                job_info.metric_value = float(result["metric"])
                            except Exception as e:
                                # Postprocess failed, returned no usable metric,
                                # or produced a non-finite value the GP cannot
                                # use. Record METRIC_FAIL with the specific
                                # reason for later debugging.
                                self.logger.error(
                                    f"Error post-processing job {job_id}: {e}"
                                )
                                with self._state_lock:
                                    # Only downgrade a still-COMPLETED job; a
                                    # cancel recorded meanwhile takes precedence.
                                    if job_info.status == JobStatus.COMPLETED:
                                        job_info.status = JobStatus.METRIC_FAIL
                                        job_info.metric_value = None
                                        job_info.error_message = (
                                            f"Postprocess exception: {e}"
                                            if not isinstance(e, (ValueError, TypeError))
                                            else str(e)
                                        )

                        # Transition job to completed:
                        # - Move JobInfo from _active_jobs to _completed_jobs.
                        # - Persist registry immediately to survive restarts.
                        # pop() tolerates a job cancel_job already moved.
                        with self._state_lock:
                            if self._active_jobs.pop(job_id, None) is not None:
                                self._completed_jobs[job_id] = job_info

                        # Save job registry
                        self._save_job_registry()

                        self.logger.info(f"Job {job_id} completed with status {status}")

                # If no active jobs, exit loop
                if not self.list_active_jobs():
                    self.logger.info("No active jobs, stopping monitor")
                    break

                # Wait before checking again
                await asyncio.sleep(self.poll_interval)
        except asyncio.CancelledError:
            self.logger.info("Job monitor cancelled")
            raise
        except Exception as e:
            self.logger.error(f"Error in job monitor: {e}")
            raise

    async def submit_batch_jobs(
        self,
        setup_tool_name: str,
        param_list: list[dict[str, object]],
        *,
        run_dir_prefix: str = "batch_run",
        postprocess_tool_name: str | None = None,
    ) -> list[str]:
        """Submit a batch of jobs with different parameters.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.

        Args:
            setup_tool_name: Name of the setup tool to use
            param_list: List of parameter dictionaries for each job
            run_dir_prefix: Prefix for run directories
            postprocess_tool_name: Name of post-processing tool to use when jobs
                complete

        Returns:
            List of job IDs for the submitted jobs
        """
        job_ids = []

        # Submit each job with a unique run directory
        for i, params in enumerate(param_list):
            run_dir = f"{run_dir_prefix}_{i:04d}"

            try:
                job_id = await self.submit_job(
                    setup_tool_name=setup_tool_name,
                    params=params,
                    run_dir=run_dir,
                    postprocess_tool_name=postprocess_tool_name,
                )
                job_ids.append(job_id)

                # Limit concurrent jobs if needed
                if len(job_ids) >= self.max_concurrent_jobs:
                    self.logger.info(
                        f"Reached max concurrent jobs ({self.max_concurrent_jobs}), "
                        "waiting..."
                    )
                    # Wait for at least one job to complete
                    while len(self._active_jobs) >= self.max_concurrent_jobs:
                        await asyncio.sleep(self.poll_interval)
            except Exception as e:
                self.logger.error(f"Error submitting job {i}: {e}")

        return job_ids

    async def wait_for_jobs(
        self, job_ids: list[str], timeout: float | None = None
    ) -> dict[str, JobStatus]:
        """Wait for a list of jobs to reach a terminal state.

        A job is finished once its status is terminal (see
        :meth:`JobStatus.is_terminal`): COMPLETED, CANCELLED, or any failure
        status. Unknown job ids are reported as UNKNOWN and do not block.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.

        Args:
            job_ids: List of job IDs to wait for
            timeout: Maximum time to wait in seconds (None for no timeout)

        Returns:
            Dictionary mapping job IDs to their final status (or their current
            status, if the timeout expired first)
        """
        # Start time for timeout calculation
        start_time = time.time()

        # Ensure job monitor is running
        await self.start_job_monitor()

        # Initialize result dictionary
        result = {job_id: JobStatus.UNKNOWN for job_id in job_ids}

        # Wait for all jobs to complete or timeout
        while True:
            # Check if all jobs are complete
            all_complete = True
            for job_id in job_ids:
                # Get current status
                job_info = self.get_job_info(job_id)
                if job_info is None:
                    result[job_id] = JobStatus.UNKNOWN
                    continue

                result[job_id] = job_info.status

                # If job is not in a terminal state, we're not done. Use the
                # shared helper rather than a hard-coded list: the specific
                # failures (SIMULATION_FAIL, METRIC_FAIL, SETUP_FAIL,
                # SUBMIT_FAIL) are terminal too, and check_job_status records the
                # status tool's FAILED as SIMULATION_FAIL, so a list containing
                # only FAILED would never match a failed simulation.
                if not job_info.status.is_terminal():
                    all_complete = False

            # If all jobs are complete, we're done
            if all_complete:
                break

            # Check for timeout
            if timeout is not None and (time.time() - start_time) > timeout:
                self.logger.warning(f"Timeout waiting for jobs: {job_ids}")
                break

            # Wait before checking again
            # Check more frequently when waiting
            await asyncio.sleep(min(5, self.poll_interval))

        return result

    def get_job_info(self, job_id: str) -> JobInfo | None:
        """Get information about a job.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.

        Args:
            job_id: ID of the job to get information for

        Returns:
            JobInfo object or None if job not found
        """
        # Single locked lookup: another thread may move the job between the
        # active and completed maps.
        with self._state_lock:
            return self._active_jobs.get(job_id) or self._completed_jobs.get(job_id)

    def list_active_jobs(self) -> list[str]:
        """List IDs of all active jobs.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.
        """
        with self._state_lock:
            return list(self._active_jobs.keys())

    def list_completed_jobs(self) -> list[str]:
        """List IDs of all completed jobs.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.
        """
        with self._state_lock:
            return list(self._completed_jobs.keys())

    async def cancel_job(
        self,
        job_id: str,
        *,
        reason: str = "user",
        check_status_args: dict[str, object] | None = None,
    ) -> bool:
        """Cancel a running job (scheduler action + optimistic local mark).

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.

        This performs a real cancellation in two phases:

        1. **Optimistic local mark.** Under the agent's state lock, the job is
           marked ``CANCELLED`` and moved from the active set to the completed
           set, recording ``reason`` on the :class:`JobInfo`. This happens
           first so a concurrent monitor poll cannot record the kill itself as
           a failure: :meth:`check_job_status` never overwrites a terminal
           status. A job that is already terminal is left unchanged.
        2. **Scheduler action.** If a ``cancel_tool`` was configured it is
           invoked with ``job_id`` (plus any opportunistic optional args it
           declares, e.g. ``PATH_TO_OUTPUT`` / ``SIM_OUTPUT_FILE``). Otherwise
           the built-in :meth:`_scancel_fallback` issues ``scancel`` when it is
           discoverable on PATH. Failures are logged, not raised, because
           cancellation is best-effort and idempotent.

        If a job finishes at the same instant it is cancelled, the cancel wins
        (the deliberate action); a walltime-cancelled trial is resubmitted on
        resume.

        Args:
            job_id: ID of the job to cancel.
            reason: Why the job is being cancelled. Persisted on the JobInfo so
                resume logic can distinguish user-initiated stops (``"user"``,
                not resubmitted) from orchestrator walltime shutdowns
                (``"orchestrator_walltime"``, resubmitted). Defaults to
                ``"user"`` for backward compatibility with older callers.
            check_status_args: Optional extra kwargs (e.g. from YAML) that a
                cancel tool may need; only keys the tool actually declares are
                forwarded.

        Returns:
            True if the job was cancelled or already finished, False if the
            job_id is unknown.
        """
        job_info = self.get_job_info(job_id)
        if job_info is None:
            self.logger.warning(f"Job {job_id} not found")
            return False

        # Phase 1: record the cancellation locally, under the state lock. This
        # comes *before* the scheduler action so a concurrent monitor poll (on
        # the orchestration thread) can never see the job dying while it still
        # looks active and record the kill as a failure: check_job_status will
        # not overwrite a terminal status. The re-check under the lock means a
        # job already finished (or cancelled) is left alone, and no scheduler
        # cancel is issued for it.
        with self._state_lock:
            if job_info.status.is_terminal():
                return True
            job_info.status = JobStatus.CANCELLED
            job_info.end_time = time.time()
            job_info.cancel_reason = reason
            if self._active_jobs.pop(job_id, None) is not None:
                self._completed_jobs[job_id] = job_info

        # Phase 2: issue the scheduler-level cancellation (best-effort). The
        # local mark stands even if this fails or no scheduler is available, so
        # local state matches the user's/orchestrator's intent.
        self._issue_cancel(job_id, job_info, check_status_args)
        self._save_job_registry()
        self.logger.info(f"Marked job {job_id} as CANCELLED (reason={reason})")
        return True

    def _issue_cancel(
        self,
        job_id: str,
        job_info: JobInfo,
        check_status_args: dict[str, object] | None,
    ) -> None:
        """Issue the scheduler-level cancellation for a job (best-effort).

        Dispatches to the configured ``cancel_tool`` if present, otherwise to
        the built-in SLURM :meth:`_scancel_fallback`. All exceptions are caught
        and logged; cancellation must never raise from here because callers
        proceed to optimistically mark local state regardless.

        Args:
            job_id: Scheduler job id to cancel.
            job_info: The tracked JobInfo (used to supply optional context args
                such as ``PATH_TO_OUTPUT`` / ``SIM_OUTPUT_FILE`` when the tool
                declares them).
            check_status_args: Optional extra kwargs to forward when declared.
        """
        try:
            if self._cancel_tool is not None:
                # Build kwargs starting with the always-required job_id.
                cancel_kwargs: dict[str, object] = {"job_id": job_id}

                # Opportunistically pass optional context args when the tool's
                # args_schema declares them. This mirrors the submit_tool
                # SIM_OUTPUT_FILE probing pattern and supports non-SLURM
                # environments (e.g. a frontend cancel tool reading a PID file
                # under PATH_TO_OUTPUT).
                if hasattr(self._cancel_tool, "args_schema"):
                    fields = _field_list_from_args_schema(
                        getattr(self._cancel_tool, "args_schema")
                    )
                    field_names = {field[0] for field in fields}
                    if "PATH_TO_OUTPUT" in field_names:
                        cancel_kwargs["PATH_TO_OUTPUT"] = job_info.run_dir
                    if "SIM_OUTPUT_FILE" in field_names:
                        cancel_kwargs["SIM_OUTPUT_FILE"] = job_info.sim_output_file
                    # Forward any explicitly-provided extra args the tool
                    # declares (without overriding what we already set).
                    if check_status_args and isinstance(check_status_args, dict):
                        for k, v in check_status_args.items():
                            if k in field_names and k not in cancel_kwargs:
                                cancel_kwargs[k] = v

                self._cancel_tool.invoke(cancel_kwargs)
                self.logger.info(
                    f"Invoked cancel tool '{self._cancel_name}' for job {job_id}"
                )
            else:
                # No explicit cancel tool: attempt the built-in SLURM fallback.
                self._scancel_fallback(job_id)
        except Exception as e:
            # Best-effort: log and continue to local bookkeeping.
            self.logger.warning(f"Scheduler cancel for job {job_id} failed: {e}")

    def _scancel_fallback(self, job_id: str) -> bool:
        """Built-in SLURM ``scancel`` fallback used when no cancel tool exists.

        Guarded so non-SLURM environments are unaffected: only runs ``scancel``
        when it is discoverable via :func:`shutil.which`. If ``scancel`` is not
        found, logs a clear warning and returns ``False`` (the caller then
        proceeds with local-only bookkeeping). ``scancel`` is idempotent, so a
        non-zero return code (e.g. an already-finished job) is treated as
        best-effort success rather than an error.

        Args:
            job_id: Scheduler job id to cancel.

        Returns:
            True if a ``scancel`` process was launched (regardless of its exit
            code), False if ``scancel`` was not available on PATH.
        """
        scancel_path = shutil.which("scancel")
        if scancel_path is None:
            self.logger.warning(
                "scancel not found on PATH; performing local-only cancellation "
                f"for job {job_id}. Supply a cancel_tool for non-SLURM "
                "schedulers."
            )
            return False

        try:
            result = subprocess.run(
                [scancel_path, str(job_id)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode != 0:
                # Not fatal: scancel is idempotent; the job may already be gone.
                self.logger.info(
                    f"scancel {job_id} returned {result.returncode} "
                    f"(treated as best-effort): {result.stderr.strip()}"
                )
            else:
                self.logger.info(f"scancel {job_id} succeeded")
        except Exception as e:
            self.logger.warning(f"scancel {job_id} raised: {e}")
        return True

    def list_setup_failures(self) -> list[JobInfo]:
        """List all jobs that failed during setup or submission.

        Returns jobs from the completed registry whose status is SETUP_FAIL
        or SUBMIT_FAIL.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.

        Returns:
            List of JobInfo objects for setup/submit failures
        """
        failures = []
        for job_info in self._completed_jobs.values():
            if job_info.status in (
                JobStatus.SETUP_FAIL,
                JobStatus.SUBMIT_FAIL,
            ):
                failures.append(job_info)
        return failures

    async def cleanup(self) -> None:
        """Clean up resources and save job registry.

        Note: Programmatic API only. Not invocable by a prompt-based LLM
        agent.
        """
        await self.stop_job_monitor()
        self._save_job_registry()
