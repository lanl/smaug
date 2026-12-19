"""Controller process for SLURM-driven optimization.

- Instantiates agents from toolpack
- starts the optimization run programmatically (not via LLM)
- periodically writes status.json to the run directory
- exits when done

Usage (prototype):
  python -m smaug.orchestrator.optimize_runner \
    --toolpack examples/toy_cli/branin.toolpack.yaml \
    --run-spec examples/toy_cli/branin.run.yaml \
    [--status-interval 15]

This runner does not require an LLM. It uses the toolpack to instantiate an
AsyncSimAgent and wires it into an AsyncSimOptAgent. It then starts an
optimization run via the programmatic API and writes status.json and events.log
under the run directory until completion.
"""

import os
import sys
import json
import time
import argparse
import asyncio
import signal
import types
from pathlib import Path

import yaml

from smaug.toolpack import load_toolpack
from smaug.agents.async_simoptagent import (
    AsyncSimOptAgent,
    DiagnosticsConfig,
    OptimizationRun,
    OptimizerConfig,
    DEFAULT_MAX_TOTAL_JOBS,
)


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _append_event(run_dir: str, message: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts} | {message}\n"
    try:
        with open(os.path.join(run_dir, "events.log"), "a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


def _setup_signal_handlers(
    run_dir: str,
    run: OptimizationRun,
    opt_agent: AsyncSimOptAgent,
) -> None:
    """Setup signal handlers for graceful shutdown.

    Registers handlers for SIGUSR1, SIGTERM, and SIGINT that:
    1. Log the signal receipt
    2. Write stop.flag with cancel_jobs=True
    3. Mark the run as done
    4. Cancel the orchestration task

    Args:
        run_dir: Path to run directory for logging and stop flag
        run: OptimizationRun object to mark as done
        opt_agent: AsyncSimOptAgent to cancel tasks
    """

    def handle_signal(signum: int, frame: types.FrameType | None) -> None:
        # Note: frame argument is required by Python's signal handler interface
        # (signal.signal expects handlers with signature: handler(signum, frame))
        # even though we don't use it in this implementation.

        # Get signal name for logging
        try:
            signal_name = signal.Signals(signum).name
        except (ValueError, AttributeError):
            signal_name = str(signum)

        _append_event(run_dir, f"signal_received | signal={signal_name}")

        # Write stop flag with cancel_jobs=True
        stop_flag = os.path.join(run_dir, STOP_FLAG)
        try:
            with open(stop_flag, "w", encoding="utf-8") as f:
                # A signal-driven stop is a walltime/clean-shutdown event: jobs
                # are cancelled to leave a clean slate but SHOULD be resubmitted
                # on resume. Encode that intent via cancel_reason so resume can
                # distinguish this from a user-initiated `smaug stop`.
                json.dump(
                    {
                        "cancel_jobs": True,
                        "cancel_reason": "orchestrator_walltime",
                        "signal": signal_name,
                    },
                    f,
                )
            _append_event(
                run_dir,
                "stop_flag_written | cancel_jobs=True | "
                "cancel_reason=orchestrator_walltime",
            )
        except Exception as e:
            _append_event(run_dir, f"error_writing_stop_flag | error={e}")

        # Mark run as done to stop orchestration loop
        run.done = True
        _append_event(run_dir, "run_marked_done")

        # Cancel the orchestration task
        task = opt_agent.run_task
        if task and not task.done():
            try:
                task.cancel()
                _append_event(run_dir, "orchestration_task_cancelled")
            except Exception as e:
                _append_event(run_dir, f"error_cancelling_task | error={e}")

    # Register handlers for all three signals
    signal.signal(signal.SIGUSR1, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    _append_event(run_dir, "signal_handlers_registered | signals=SIGUSR1,SIGTERM,SIGINT")


def _write_json(path: str, data: object) -> None:
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


# Stop requests are files in the run directory. ``smaug stop`` and the signal
# handler write STOP_FLAG; once a run loop has acted on it the flag is renamed to
# HANDLED_STOP_FLAG. Consuming it matters: a flag left in place would be read by
# the next resume of this run as a fresh request and stop it on its first tick.
# A flag written while no orchestrator is running (e.g. ``smaug stop`` on a
# resume job still queued in SLURM) is intentionally honored by the next start.
STOP_FLAG = "stop.flag"
HANDLED_STOP_FLAG = "stop.flag.handled"


def _read_stop_flag(path: str) -> tuple[bool, str, str | None]:
    """Parse a stop flag into its cancellation directive.

    The flag is JSON (written by ``smaug stop`` and the signal handler), with a
    YAML fallback for hand-written flags. An empty file, or content that is not
    a mapping, is a plain stop with the defaults.

    Args:
        path: Path of the stop flag.

    Returns:
        ``(cancel_jobs, cancel_reason, error)``. ``cancel_reason`` defaults to
        ``"user"`` so legacy flags (written before cancel_reason existed, and by
        ``smaug stop``) keep the safe "do not auto-resubmit" behavior; the signal
        handler writes ``"orchestrator_walltime"`` to opt into resubmission on
        resume. ``error`` describes a flag that could not be read or parsed (the
        defaults are returned with it), else ``None``.
    """
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except Exception as e:
        return False, "user", str(e)
    try:
        payload = json.loads(text)
    except Exception:
        try:
            payload = yaml.safe_load(text)
        except Exception as e:
            return False, "user", str(e)
    if not isinstance(payload, dict):
        return False, "user", None
    cancel_jobs = bool(payload.get("cancel_jobs", False))
    return cancel_jobs, str(payload.get("cancel_reason", "user")), None


def _consume_stop_flag(run_dir: str) -> None:
    """Rename the handled stop flag so a later resume does not re-read it.

    Args:
        run_dir: Run directory holding the flag.
    """
    src = os.path.join(run_dir, STOP_FLAG)
    try:
        # os.replace overwrites a stop.flag.handled left by an earlier stop.
        os.replace(src, os.path.join(run_dir, HANDLED_STOP_FLAG))
        _append_event(run_dir, f"stop_flag_consumed | renamed_to={HANDLED_STOP_FLAG}")
    except Exception as e:
        _append_event(run_dir, f"error_consuming_stop_flag | error={e}")


def _cancel_jobs_for_stop(
    run_dir: str,
    opt_agent: AsyncSimOptAgent,
    run: OptimizationRun,
    cancel_reason: str,
) -> None:
    """Cancel the run's outstanding simulation jobs, recording events.

    Args:
        run_dir: Run directory for event logging.
        opt_agent: Agent owning the run.
        run: The run whose jobs are cancelled.
        cancel_reason: Reason persisted on each cancelled job.
    """
    _append_event(run_dir, f"cancelling_simulation_jobs | cancel_reason={cancel_reason}")
    try:
        asyncio.run(opt_agent.cancel_all_jobs(run, reason=cancel_reason))
        _append_event(run_dir, "simulation_jobs_cancelled")
    except Exception as e:
        _append_event(run_dir, f"error_cancelling_jobs | error={e}")


def _handle_stop_request(
    run_dir: str, opt_agent: AsyncSimOptAgent, run: OptimizationRun
) -> dict[str, object]:
    """Act on a stop flag found while the run is still active.

    Stops orchestration, cancels jobs if the flag asks for it, marks the run
    done, and consumes the flag.

    Args:
        run_dir: Run directory holding the flag.
        opt_agent: Agent owning the run.
        run: The active run to stop.

    Returns:
        Stop details to record in ``status.json`` (``stopped``,
        ``cancelled_jobs``, ``cancel_reason``).
    """
    cancel_jobs, cancel_reason, error = _read_stop_flag(os.path.join(run_dir, STOP_FLAG))
    if error is not None:
        _append_event(run_dir, f"error_reading_stop_flag | error={error}")
    _append_event(
        run_dir,
        f"run_stop_requested | cancel_jobs={cancel_jobs} | "
        f"cancel_reason={cancel_reason}",
    )

    # Cancel orchestration and optionally cancel outstanding sim jobs
    task = opt_agent.run_task
    if task and not task.done():
        task.cancel()
    if cancel_jobs:
        _cancel_jobs_for_stop(run_dir, opt_agent, run, cancel_reason)

    run.done = True
    _consume_stop_flag(run_dir)
    return {
        "stopped": True,
        "cancelled_jobs": cancel_jobs,
        "cancel_reason": cancel_reason,
    }


def _handle_exit_stop_flag(
    run_dir: str, opt_agent: AsyncSimOptAgent, run: OptimizationRun
) -> dict[str, object] | None:
    """Act on a stop flag found once the run is already done.

    This is how signal-driven stops are completed: the signal handler (e.g.
    SIGUSR1 ahead of the backend walltime) writes the flag and marks the run
    done itself, so the active-run path never sees it. Also covers a flag that
    appears in the same tick the run finishes.

    Args:
        run_dir: Run directory that may hold a flag.
        opt_agent: Agent owning the run.
        run: The finished run.

    Returns:
        Stop details for ``status.json``, or ``None`` if there is no flag.
    """
    path = os.path.join(run_dir, STOP_FLAG)
    if not os.path.exists(path):
        return None
    cancel_jobs, cancel_reason, error = _read_stop_flag(path)
    if error is not None:
        _append_event(run_dir, f"error_reading_stop_flag | error={error}")
    if cancel_jobs:
        _cancel_jobs_for_stop(run_dir, opt_agent, run, cancel_reason)
    _consume_stop_flag(run_dir)
    return {
        "stopped": True,
        "cancelled_jobs": cancel_jobs,
        "cancel_reason": cancel_reason,
    }


def _write_json_atomic(path: str, data: object) -> None:
    """Write JSON atomically (temp file + os.replace).

    Unlike :func:`_write_json` (a plain best-effort write), this writes to a
    sibling temp file and atomically renames it into place, so a crash or
    ``kill`` mid-write can never leave a truncated/corrupt file. Used for
    ``bo_diagnostics.json``, which is read-modify-written on every BO tick.
    """
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except Exception:
        # Best-effort cleanup of the temp file; never propagate (diagnostics
        # persistence must not disrupt the run).
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass


def _downsample_ticks(
    ticks: list[dict], max_retained: int, downsample_factor: int
) -> list[dict]:
    """Cap the retained tick list, downsampling older records.

    When ``len(ticks) > max_retained``, keep every ``downsample_factor``-th of
    the OLDER records while always preserving the first and last records and the
    most recent tail, so the full-history *trend* is preserved (plan decision 1).
    Monotonic ``tick_index`` ordering is preserved because we only drop, never
    reorder.
    """
    n = len(ticks)
    if n <= max_retained:
        return ticks
    if downsample_factor < 2:
        downsample_factor = 2

    # Keep the most recent half of the budget verbatim (the freshest signal),
    # and downsample everything older.
    tail_keep = max(1, max_retained // 2)
    tail = ticks[-tail_keep:]
    head = ticks[:-tail_keep]

    # Always keep the very first record; downsample the rest of the head.
    kept_head: list[dict] = []
    for i, rec in enumerate(head):
        if i == 0 or (i % downsample_factor == 0):
            kept_head.append(rec)

    result = kept_head + tail
    # If still over budget after downsampling, thin the head further.
    while len(result) > max_retained and len(kept_head) > 2:
        kept_head = [kept_head[0]] + kept_head[2::downsample_factor]
        result = kept_head + tail
    return result


def _append_bo_diagnostics(
    run_dir: str,
    records: list[dict],
    reference: dict | None,
    run_id: str,
    goal: str,
    dim: int,
    param_names: list[str],
    optimizer_resolved: dict | None,
    cfg: "DiagnosticsConfig",
) -> None:
    """Read-modify-write ``bo_diagnostics.json``, appending new tick records.

    Owns all file I/O for the diagnostics file (the agent only accumulates
    per-tick dicts and hands them over via ``drain_diagnostics()``). Builds/
    refreshes the top-level envelope (``version``/``run_id``/``goal``/``dim``/
    ``param_names``/``optimizer_resolved``/``reference``), appends the new
    ``records`` to ``ticks[]``, applies the retention cap with downsampling, and
    writes atomically. Never raises: diagnostics persistence must not disrupt the
    run.

    Args:
        run_dir: Run directory (file is ``<run_dir>/bo_diagnostics.json``).
        records: New per-tick records drained from the agent (may be empty).
        reference: The one-time reference block (yardsticks); written once.
        run_id: Run identifier for the envelope.
        goal: ``max`` / ``min``.
        dim: Problem dimension.
        param_names: Normalized-space parameter names.
        optimizer_resolved: Resolved optimizer block (context for analysis).
        cfg: Diagnostics config (retention cap + downsample factor).
    """
    if not records:
        return
    path = os.path.join(run_dir, "bo_diagnostics.json")
    try:
        existing: dict = {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}

        ticks = existing.get("ticks")
        if not isinstance(ticks, list):
            ticks = []
        ticks.extend(records)
        ticks = _downsample_ticks(ticks, cfg.max_ticks_retained, cfg.downsample_factor)

        envelope = {
            "version": 1,
            "run_id": run_id,
            "goal": goal,
            "dim": dim,
            "param_names": list(param_names),
            "optimizer_resolved": optimizer_resolved or {},
            # Write reference once; keep the existing one on later appends.
            "reference": existing.get("reference") or (reference or {}),
            "ticks": ticks,
        }
        _write_json_atomic(path, envelope)
    except Exception:
        pass


def _drain_and_write_diagnostics(
    run_dir: str,
    opt_agent: AsyncSimOptAgent,
    run: OptimizationRun,
) -> None:
    """Drain pending diagnostics from the agent and persist them.

    Called from the runner's status loops. A no-op when diagnostics are disabled
    or nothing is pending. Never raises.
    """
    try:
        if not run.diagnostics.enabled:
            return
        records = opt_agent.drain_diagnostics()
        if not records:
            return
        _append_bo_diagnostics(
            run_dir=run_dir,
            records=records,
            reference=opt_agent.diagnostics_reference(),
            run_id=run.run_id,
            goal=run.goal,
            dim=int(run.codec.dim),
            param_names=[d.name for d in run.codec.dims],
            optimizer_resolved=(
                run.optimizer.to_dict()
                if getattr(run, "optimizer", None) is not None
                else {}
            ),
            cfg=run.diagnostics,
        )
    except Exception:
        pass


def load_run_spec(path: str) -> dict:
    """Load optimization-problem specification YAML."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("run spec YAML must be a mapping at the top level")
    return data


def _warn_on_toolpack_mismatch(run_dir: str, current_toolpack_raw: dict) -> None:
    """Emit warnings if the resume toolpack differs from the saved one.

    On resume we compare the toolpack supplied on the command line against the
    ``toolpack.resolved.json`` snapshot written when the run was first created.
    This is a *soft* check: any differences are reported (to stderr and the event
    log) but never block the resume. The rationale is that updating tool
    implementations between runs is a normal workflow, whereas changing the set
    of tool roles/names usually signals an accidental mismatch the user should be
    aware of.

    Args:
        run_dir: Existing run directory containing toolpack.resolved.json.
        current_toolpack_raw: The raw toolpack dict loaded for this resume.
    """
    saved_path = os.path.join(run_dir, "toolpack.resolved.json")
    if not os.path.exists(saved_path):
        # No baseline to compare against (e.g., very old run dir). Nothing to do.
        return

    try:
        with open(saved_path, encoding="utf-8") as f:
            saved = json.load(f)
    except Exception as e:
        # A corrupt/unreadable snapshot shouldn't block resume; just note it.
        print(
            f"Warning: could not read saved toolpack for comparison: {e}",
            file=sys.stderr,
        )
        _append_event(run_dir, f"toolpack_compare_skipped | error={e}")
        return

    if not isinstance(saved, dict):
        return

    # Compare declared version (informational only).
    if saved.get("version") != current_toolpack_raw.get("version"):
        msg = (
            "toolpack version mismatch on resume | "
            f"saved={saved.get('version')} "
            f"current={current_toolpack_raw.get('version')}"
        )
        print(f"Warning: {msg}", file=sys.stderr)
        _append_event(run_dir, f"warning | {msg}")

    # Compare the set of tool roles/names. A differing key set is the most
    # likely sign of an accidental toolpack swap.
    saved_tools = saved.get("tools", {})
    current_tools = current_toolpack_raw.get("tools", {})
    if isinstance(saved_tools, dict) and isinstance(current_tools, dict):
        if set(saved_tools.keys()) != set(current_tools.keys()):
            msg = (
                "toolpack tool names changed on resume | "
                f"saved={sorted(saved_tools.keys())} "
                f"current={sorted(current_tools.keys())}"
            )
            print(f"Warning: {msg}", file=sys.stderr)
            _append_event(run_dir, f"warning | {msg}")


def prepare_run_directory(
    workspace: str,
    run_prefix: str,
    setup_tool_name: str,
    toolpack_raw: dict,
    run_spec: dict,
) -> tuple[str, str]:
    """Create run directory structure and write config files.

    This function creates the run directory before the optimization starts,
    allowing the sbatch script to reference it for output/error redirection.

    The directory structure matches what AsyncSimOptAgent.start_run() creates:
    {workspace}/{run_prefix}_{setup_tool_name}/{run_id}/

    Args:
        workspace: Base workspace directory from toolpack
        run_prefix: Prefix for run directory name (from run_spec)
        setup_tool_name: Name of the setup tool (from run_spec)
        toolpack_raw: Raw toolpack dict to persist
        run_spec: Run specification dict to persist

    Returns:
        Tuple of (run_dir_path, run_id) where run_dir_path is the absolute path
        to the created run directory and run_id is the generated run identifier

    Raises:
        OSError: If directory creation fails
    """
    # Generate unique run_id (matches format in AsyncSimOptAgent.start_run)
    run_id = (
        time.strftime("opt-%Y%m%d-%H%M%S-") + f"{int(time.time() * 1000) % 10000:04d}"
    )

    # Create directory structure matching AsyncSimOptAgent.start_run()
    # {workspace}/{run_prefix}_{setup_tool_name}/{run_id}/
    run_dir = os.path.abspath(
        os.path.join(workspace, run_prefix + f"_{setup_tool_name}", run_id)
    )

    # Create directory structure
    _ensure_dir(run_dir)

    # Write config files for traceability
    _write_json(os.path.join(run_dir, "toolpack.resolved.json"), toolpack_raw)
    _write_json(os.path.join(run_dir, "run_spec.json"), run_spec)

    # Initialize events log
    _append_event(run_dir, f"run_directory_created | path={run_dir}")

    return run_dir, run_id


def main(argv: list[str] | None = None) -> int:
    """Start optimization process.

    Includes initialization of agents specified by YAML files and validation of agent
    tools.
    """
    parser = argparse.ArgumentParser(description="Optimization runner (no LLM)")
    parser.add_argument("--toolpack", required=True, help="Path to toolpack YAML")
    parser.add_argument("--run-spec", required=True, help="Path to run spec YAML")
    parser.add_argument(
        "--run-dir",
        required=False,
        help="Pre-created run directory (optional, for sbatch submission)",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=None,
        help="Seconds between status writes (defaults to tick_seconds)",
    )

    args = parser.parse_args(argv)

    # Resolve inputs
    toolpack_path = os.path.abspath(args.toolpack)
    run_spec_path = os.path.abspath(args.run_spec)

    # Load toolpack and build subagent (no LLM)
    try:
        tp = load_toolpack(toolpack_path)
        # Don't create workspace directory if running backend. In the case of backend
        # submission the initialization of AsyncSimOptAgent takes place relative to
        # args.run_dir which is within the appropriate `tp.workspace` so we extract
        # `workspace` which is two levels up from `args.run_dir`.
        # NOTE: Existence of args.run_dir is the trigger for backend submission
        if args.run_dir:
            tp.workspace = str(Path(args.run_dir).parent.parent)

        sim_agent = tp.create_async_simagent()
    except Exception as e:
        print(f"Error loading toolpack: {e}", file=sys.stderr)
        return 2

    # Build the optimizer agent (no LLM), nest subagent workspace under tp.workspace
    try:
        # Don't create workspace directory if running backend. In the case of backend
        # submission the initialization of AsyncSimOptAgent takes place relative to
        # args.run_dir which is within the appropriate `tp.workspace` so we extract
        # `workspace` which is two levels up from `args.run_dir`.
        # NOTE: Existence of args.run_dir is the trigger for backend submission
        if args.run_dir:
            opt_agent = AsyncSimOptAgent(
                workspace=str(Path(args.run_dir).parent.parent),
                sim_agent=sim_agent,
                override_subagent_workspaces=False,
            )
        else:
            opt_agent = AsyncSimOptAgent(
                workspace=tp.workspace,
                sim_agent=sim_agent,
                override_subagent_workspaces=False,
            )
    except Exception as e:
        print(f"Error creating optimizer agent: {e}", file=sys.stderr)
        return 2

    # Load run spec
    try:
        rs = load_run_spec(run_spec_path)
    except Exception as e:
        print(f"Error loading run spec: {e}", file=sys.stderr)
        return 2

    # Extract required/optional params
    # Validate the raw value before converting: str(None) would turn a missing
    # key into the truthy string "None" and skip this check.
    raw_setup_tool = rs.get("setup_tool_name")
    if not isinstance(raw_setup_tool, str) or not raw_setup_tool.strip():
        print("Error: run spec missing 'setup_tool_name'", file=sys.stderr)
        return 2
    setup_tool_name = raw_setup_tool.strip()

    space_node = rs.get("space")
    if not isinstance(space_node, dict):
        print("Error: run spec 'space' must be a mapping", file=sys.stderr)
        return 2
    space_json = json.dumps(space_node)

    goal = str(rs.get("goal", "max")).lower()
    total_evals = int(rs.get("total_evals", 10))
    init_batch_size = int(rs.get("init_batch_size", 4))
    max_concurrent_jobs = int(rs.get("max_concurrent_jobs", 4))
    if "max_total_jobs" in rs:
        max_total_jobs = int(rs["max_total_jobs"])
    else:
        max_total_jobs = DEFAULT_MAX_TOTAL_JOBS
        print(
            f"Note: 'max_total_jobs' not set in run spec; defaulting to "
            f"{DEFAULT_MAX_TOTAL_JOBS} to guard against an indefinite run "
            f"(e.g., if the setup tool fails for every proposed candidate). "
            f"Set 'max_total_jobs' in the run spec to override.",
            file=sys.stderr,
        )
    tick_seconds = float(rs.get("tick_seconds", 15.0))

    run_prefix = str(rs.get("run_prefix", "async_opt"))
    deck_filename = str(rs.get("deck_filename")) if rs.get("deck_filename") else None
    sim_output_file = str(rs.get("sim_output_file", "sim.output"))

    if rs.get("postprocess_tool_name"):
        postprocess_tool_name = str(rs.get("postprocess_tool_name"))
    else:
        postprocess_tool_name = None

    if isinstance(rs.get("setup_args"), dict):
        setup_args = rs.get("setup_args")
    else:
        setup_args = None

    if isinstance(rs.get("submit_args"), dict):
        submit_args = rs.get("submit_args")
    else:
        submit_args = None

    if isinstance(rs.get("check_status_args"), dict):
        check_status_args = rs.get("check_status_args")
    else:
        check_status_args = None

    if isinstance(rs.get("post_args"), dict):
        post_args = rs.get("post_args")
    else:
        post_args = None

    # Parse and validate the optional nested `optimizer:` block into a typed
    # config. A missing/empty block yields all defaults, which reproduce the
    # previously-hardcoded BoTorch/GPyTorch/Sobol behavior exactly. Validation
    # errors are surfaced here (before any jobs are submitted) with actionable
    # messages, matching the fail-fast style of the other run-spec checks.
    try:
        optimizer_config = OptimizerConfig.from_dict(rs.get("optimizer"))
    except Exception as e:
        print(f"Error in run spec 'optimizer' block: {e}", file=sys.stderr)
        return 2

    # Persist the *resolved* optimizer config back into the run-spec dict so that
    # run_spec.json records the exact tunables used (including defaults), enabling
    # reproducibility and correct resume merging.
    rs["optimizer"] = optimizer_config.to_dict()

    # Parse/validate the optional nested `diagnostics:` block (BO health-
    # diagnostics persistence). Like `optimizer:`, a missing/empty block yields
    # defaults (diagnostics ON, 500 retained ticks, downsample factor 2). Persist
    # the resolved block into the run-spec so run_spec.json records it.
    try:
        diagnostics_config = DiagnosticsConfig.from_dict(rs.get("diagnostics"))
    except Exception as e:
        print(f"Error in run spec 'diagnostics' block: {e}", file=sys.stderr)
        return 2
    rs["diagnostics"] = diagnostics_config.to_dict()

    # Handle run directory: use pre-created if provided, otherwise create new
    if args.run_dir:
        # Use pre-created run directory (sbatch submission path)
        run_dir = os.path.abspath(args.run_dir)
        run_id = Path(run_dir).name
        if not os.path.exists(run_dir):
            print(
                f"Error: Pre-created run directory not found: {run_dir}", file=sys.stderr
            )
            return 2

        # Verify config files exist (should have been written by prepare_run_directory)
        if not os.path.exists(os.path.join(run_dir, "toolpack.resolved.json")):
            print(
                f"Error: toolpack.resolved.json not found in {run_dir}. "
                "Was prepare_run_directory() called?",
                file=sys.stderr,
            )
            return 2
        if not os.path.exists(os.path.join(run_dir, "run_spec.json")):
            print(
                f"Error: run_spec.json not found in {run_dir}. "
                "Was prepare_run_directory() called?",
                file=sys.stderr,
            )
            return 2

        _append_event(run_dir, "run_starting | using_precreated_directory=true")
        # The pre-created run_spec.json (written by the backend submission path)
        # may not include the resolved `optimizer` block. Re-write it now so the
        # persisted spec records the exact tunables (defaults included) used for
        # this run, keeping frontend and backend submission consistent.
        _write_json(os.path.join(run_dir, "run_spec.json"), rs)
    else:
        # Create new run directory (foreground execution path)
        # NOTE: This should only get run if the optimization job is submitted on the
        # frontend.
        run_dir, run_id = prepare_run_directory(
            workspace=tp.workspace,
            run_prefix=run_prefix,
            setup_tool_name=setup_tool_name,
            toolpack_raw=tp.raw,
            run_spec=rs,
        )
        _append_event(run_dir, "run_starting | using_precreated_directory=false")

    # Start the run programmatically
    try:
        run_id = opt_agent.start_run(
            run_id=run_id,
            setup_tool_name=setup_tool_name,
            space_json=space_json,
            goal=goal,
            total_evals=total_evals,
            init_batch_size=init_batch_size,
            max_concurrent_jobs=max_concurrent_jobs,
            max_total_jobs=max_total_jobs,
            run_prefix=run_prefix,
            deck_filename=deck_filename or opt_agent.default_deck_filename,
            sim_output_file=sim_output_file,
            postprocess_tool_name=postprocess_tool_name,
            setup_args=setup_args,
            submit_args=submit_args,
            check_status_args=check_status_args,
            post_args=post_args,
            tick_seconds=tick_seconds,
            optimizer_config=optimizer_config,
            diagnostics_config=diagnostics_config,
        )
    except Exception as e:
        print(f"Error starting optimization run: {e}", file=sys.stderr)
        if "run_dir" in locals():
            _append_event(run_dir, f"run_start_failed | error={e}")
        return 3

    # Verify run directory matches what start_run created
    run = opt_agent.run
    actual_run_dir = os.path.dirname(run.registry_path)
    if args.run_dir and os.path.abspath(actual_run_dir) != os.path.abspath(run_dir):
        # This shouldn't happen, but log if it does
        _append_event(
            run_dir,
            f"warning | run_dir_mismatch | expected={run_dir} actual={actual_run_dir}",
        )

    _append_event(run_dir, f"run_started | run_id={run_id}")
    print(f"Started run_id: {run_id}")

    # Setup signal handlers for graceful shutdown
    _setup_signal_handlers(run_dir, run, opt_agent)

    # Determine status write cadence
    status_interval = float(args.status_interval or tick_seconds)

    # Periodically write status.json until the run completes
    last_write = 0.0
    # Stop details, once a stop flag has been handled (written to status.json).
    stop_info: dict[str, object] | None = None
    try:
        while True:
            now = time.time()
            if now - last_write >= status_interval:
                status = opt_agent.status_dict(run)
                _write_json(os.path.join(run_dir, "status.json"), status)
                _drain_and_write_diagnostics(run_dir, opt_agent, run)
                last_write = now

            # External stop request support: `smaug stop` (or the signal
            # handler) writes stop.flag in run_dir; see _handle_stop_request.
            if os.path.exists(os.path.join(run_dir, STOP_FLAG)) and not run.done:
                stop_info = _handle_stop_request(run_dir, opt_agent, run)
                status = opt_agent.status_dict(run)
                status.update(stop_info)
                _write_json(os.path.join(run_dir, "status.json"), status)

            if run.done:
                # A signal-driven stop leaves its flag for this exit path (the
                # handler marks the run done itself); a flag already handled
                # above was consumed, so jobs are not cancelled twice.
                if stop_info is None:
                    stop_info = _handle_exit_stop_flag(run_dir, opt_agent, run)

                # final write (keeps stop details, which status_dict omits)
                status = opt_agent.status_dict(run)
                status["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                if stop_info is not None:
                    status.update(stop_info)
                _write_json(os.path.join(run_dir, "status.json"), status)
                # Flush any diagnostics captured since the last periodic write.
                _drain_and_write_diagnostics(run_dir, opt_agent, run)
                state = "completed" if not run.error else "error"
                _append_event(run_dir, f"run_finished | state={state}")
                break

            time.sleep(min(status_interval, 5.0))

    except KeyboardInterrupt:
        _append_event(run_dir, "keyboard_interrupt | stopping")
        # Best-effort stop: mark done; orchestration will restore registry path in
        # finally
        task = opt_agent.run_task
        if task and not task.done():
            task.cancel()
        run.done = True
        status = opt_agent.status_dict(run)

        status["interrupted"] = True
        _write_json(os.path.join(run_dir, "status.json"), status)
        return 0

    except Exception as e:
        _append_event(run_dir, f"unexpected_error | error={e}")
        print(f"Unexpected error during optimization: {e}", file=sys.stderr)
        return 3

    return 0


def resume_main(argv: list[str] | None = None) -> int:
    """Resume an existing optimization run from the command line.

    This function mirrors :func:`main` but attaches to an existing run
    directory. It loads the saved ``run_spec.json`` from ``--run-dir``, applies an
    optional override run-spec (``--run-spec``) according to a
    :class:`smaug.agents.async_simoptagent.SpaceChangePolicy`, and calls
    :meth:`AsyncSimOptAgent.resume_run` to reconstruct run state and restart
    orchestration. While the run is active this function periodically writes a
    ``status.json`` file into the run directory and appends events into
    ``events.log``.

    Args:
        argv: Optional argv list (defaults to sys.argv when None).

    Returns:
        Process exit code (0 for success, non-zero for errors).
    """
    parser = argparse.ArgumentParser(description="Resume optimization run")
    parser.add_argument("--toolpack", required=True, help="Path to toolpack YAML")
    parser.add_argument("--run-dir", required=True, help="Existing run directory")
    parser.add_argument(
        "--run-spec",
        required=False,
        help="Optional override run-spec YAML to merge with saved spec",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=None,
        help="Seconds between status writes (defaults to tick_seconds)",
    )

    parser.add_argument(
        "--allow-space-additions",
        action="store_true",
        help="Allow added parameters in a resumed space",
    )
    parser.add_argument(
        "--allow-space-removals",
        action="store_true",
        help="Allow removed parameters in a resumed space",
    )
    parser.add_argument(
        "--new-param-default",
        type=float,
        default=0.5,
        help="Default normalized value for newly added params (0..1)",
    )

    args = parser.parse_args(argv)

    # Resolve inputs
    toolpack_path = os.path.abspath(args.toolpack)
    run_dir = os.path.abspath(args.run_dir)

    if not os.path.exists(run_dir):
        print(f"run_dir not found: {run_dir}")
        return 2

    # Validate new-param-default
    if not (0.0 <= float(args.new_param_default) <= 1.0):
        print("--new-param-default must be between 0.0 and 1.0")
        return 2

    # Load toolpack and build subagent (no LLM)
    tp = load_toolpack(toolpack_path)
    sim_agent = tp.create_async_simagent()

    # Warn (do not fail) if the toolpack provided for resume differs from the
    # one saved when the run was originally created. We deliberately warn rather
    # than abort: users legitimately need to update tool *implementations*
    # between runs (bug fixes, tweaks). But a changed set of tool *names* or a
    # version bump is worth flagging, since it can indicate an accidental
    # toolpack mismatch that would produce confusing results on resume.
    _warn_on_toolpack_mismatch(run_dir, tp.raw)

    # Build optimizer agent
    opt_agent = AsyncSimOptAgent(
        workspace=tp.workspace,
        sim_agent=sim_agent,
        override_subagent_workspaces=False,
    )

    # Load base run spec from the run directory
    base_spec_path = os.path.join(run_dir, "run_spec.json")
    if not os.path.exists(base_spec_path):
        print(f"run_spec.json not found in run_dir: {run_dir}")
        return 2

    try:
        base_spec = load_run_spec(base_spec_path)
    except Exception as e:
        print(f"Failed to load base run_spec.json: {e}")
        return 2

    # Load override spec if provided
    override_spec = None
    if args.run_spec:
        override_path = os.path.abspath(args.run_spec)
        if not os.path.exists(override_path):
            print(f"override run-spec not found: {override_path}")
            return 2
        try:
            override_spec = load_run_spec(override_path)
        except Exception as e:
            print(f"Failed to load override run-spec: {e}")
            return 2

    # Build a space-change policy from flags
    from smaug.agents.async_simoptagent import SpaceChangePolicy

    policy = SpaceChangePolicy(
        allow_additions=bool(args.allow_space_additions),
        allow_removals=bool(args.allow_space_removals),
        default_new_param_normalized=float(args.new_param_default),
    )

    # Merge specs according to policy before resuming
    try:
        merged_spec = opt_agent.merge_run_specs(base_spec, override_spec, policy)
    except Exception as e:
        print(f"Failed to merge run-specs: {e}")
        return 3

    # Call resume_run (async): provide merged values so resume_run's internal
    # validation sees the final desired configuration.
    # Validate the raw value before converting (see main): str(None) is "None".
    raw_setup_tool = merged_spec.get("setup_tool_name")
    if not isinstance(raw_setup_tool, str) or not raw_setup_tool.strip():
        print("Merged run spec missing 'setup_tool_name'")
        return 2
    setup_tool_name = raw_setup_tool.strip()

    # Prepare keyword args for resume_run
    resume_kwargs: dict[str, object] = {}
    if merged_spec.get("space") is not None:
        resume_kwargs["space_json"] = json.dumps(merged_spec.get("space"))
    if merged_spec.get("goal") is not None:
        resume_kwargs["goal"] = merged_spec.get("goal")
    if merged_spec.get("total_evals") is not None:
        resume_kwargs["total_evals"] = int(merged_spec.get("total_evals"))
    if merged_spec.get("init_batch_size") is not None:
        resume_kwargs["init_batch_size"] = int(merged_spec.get("init_batch_size"))
    if merged_spec.get("max_concurrent_jobs") is not None:
        resume_kwargs["max_concurrent_jobs"] = int(
            merged_spec.get("max_concurrent_jobs")
        )
    if merged_spec.get("max_total_jobs") is not None:
        resume_kwargs["max_total_jobs"] = int(merged_spec.get("max_total_jobs"))
    if merged_spec.get("run_prefix") is not None:
        resume_kwargs["run_prefix"] = str(merged_spec.get("run_prefix"))
    if merged_spec.get("deck_filename") is not None:
        resume_kwargs["deck_filename"] = str(merged_spec.get("deck_filename"))
    if merged_spec.get("sim_output_file") is not None:
        resume_kwargs["sim_output_file"] = str(merged_spec.get("sim_output_file"))
    if merged_spec.get("postprocess_tool_name") is not None:
        resume_kwargs["postprocess_tool_name"] = merged_spec.get("postprocess_tool_name")
    if merged_spec.get("setup_args") is not None:
        resume_kwargs["setup_args"] = merged_spec.get("setup_args")
    if merged_spec.get("submit_args") is not None:
        resume_kwargs["submit_args"] = merged_spec.get("submit_args")
    if merged_spec.get("check_status_args") is not None:
        resume_kwargs["check_status_args"] = merged_spec.get("check_status_args")
    if merged_spec.get("post_args") is not None:
        resume_kwargs["post_args"] = merged_spec.get("post_args")
    if merged_spec.get("tick_seconds") is not None:
        resume_kwargs["tick_seconds"] = float(merged_spec.get("tick_seconds"))
    if merged_spec.get("optimizer") is not None:
        resume_kwargs["optimizer"] = merged_spec.get("optimizer")
    if merged_spec.get("diagnostics") is not None:
        resume_kwargs["diagnostics"] = merged_spec.get("diagnostics")

    # Include policy object
    resume_kwargs["policy"] = policy

    # Validate + resolve the (already deep-merged) optimizer block so the
    # persisted run_spec.json records the exact tunables used for the resumed
    # run. Fail fast with an actionable message before restarting orchestration.
    try:
        merged_spec["optimizer"] = OptimizerConfig.from_dict(
            merged_spec.get("optimizer")
        ).to_dict()
    except Exception as e:
        print(f"Error in merged run spec 'optimizer' block: {e}")
        return 3

    # Validate + resolve the (already deep-merged) diagnostics block, mirroring
    # the optimizer handling so run_spec.json records the resolved config.
    try:
        merged_spec["diagnostics"] = DiagnosticsConfig.from_dict(
            merged_spec.get("diagnostics")
        ).to_dict()
    except Exception as e:
        print(f"Error in merged run spec 'diagnostics' block: {e}")
        return 3

    try:
        run_id = asyncio.run(
            opt_agent.resume_run(run_dir, setup_tool_name, **resume_kwargs)
        )
    except Exception as e:
        print(f"Failed to resume run: {e}")
        return 4

    # Persist resolved toolpack and merged run_spec into the run directory
    _ensure_dir(run_dir)
    _write_json(os.path.join(run_dir, "toolpack.resolved.json"), tp.raw)
    _write_json(os.path.join(run_dir, "run_spec.json"), merged_spec)

    _append_event(run_dir, f"run_resumed | run_id={run_id}")
    print(f"Resumed run_id: {run_id}")

    # Determine status cadence
    status_interval = float(
        args.status_interval or merged_spec.get("tick_seconds", 15.0)
    )

    run = opt_agent.run
    if run is None:
        print("Internal error: resumed run not registered")
        return 5

    # Setup signal handlers for graceful shutdown
    _setup_signal_handlers(run_dir, run, opt_agent)

    # Periodically write status.json until the run completes (same as main)
    last_write = 0.0
    # Stop details, once a stop flag has been handled (written to status.json).
    stop_info: dict[str, object] | None = None
    try:
        while True:
            now = time.time()
            if now - last_write >= status_interval:
                status = opt_agent.status_dict(run)
                _write_json(os.path.join(run_dir, "status.json"), status)
                _drain_and_write_diagnostics(run_dir, opt_agent, run)
                last_write = now

            # External stop request support: `smaug stop` (or the signal
            # handler) writes stop.flag in run_dir; see _handle_stop_request.
            if os.path.exists(os.path.join(run_dir, STOP_FLAG)) and not run.done:
                stop_info = _handle_stop_request(run_dir, opt_agent, run)
                status = opt_agent.status_dict(run)
                status.update(stop_info)
                _write_json(os.path.join(run_dir, "status.json"), status)

            if run.done:
                # A signal-driven stop leaves its flag for this exit path (the
                # handler marks the run done itself); a flag already handled
                # above was consumed, so jobs are not cancelled twice.
                if stop_info is None:
                    stop_info = _handle_exit_stop_flag(run_dir, opt_agent, run)

                # final write (keeps stop details, which status_dict omits)
                status = opt_agent.status_dict(run)
                status["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                if stop_info is not None:
                    status.update(stop_info)
                _write_json(os.path.join(run_dir, "status.json"), status)
                # Flush any diagnostics captured since the last periodic write.
                _drain_and_write_diagnostics(run_dir, opt_agent, run)
                state = "completed" if not run.error else "error"
                _append_event(run_dir, f"run_finished | state={state}")
                break

            time.sleep(min(status_interval, 5.0))

    except KeyboardInterrupt:
        _append_event(run_dir, "keyboard_interrupt | stopping")
        # Best-effort stop: mark done; orchestration will restore registry path in
        # finally
        task = opt_agent.run_task
        if task and not task.done():
            task.cancel()
        run.done = True
        status = opt_agent.status_dict(run)

        status["interrupted"] = True
        _write_json(os.path.join(run_dir, "status.json"), status)
        return 0

    except Exception as e:
        _append_event(run_dir, f"unexpected_error | error={e}")
        print(f"Unexpected error during optimization: {e}", file=sys.stderr)
        return 3

    return 0


def _dispatch(argv: list[str] | None = None) -> int:
    """Route module invocation to either a fresh run or a resume.

    Why this exists
    ---------------
    On the SLURM *backend*, the orchestrator is launched by the generated sbatch
    script as ``python -m smaug.orchestrator.optimize_runner ...``. That process
    runs on the compute node and is entirely separate from the frontend CLI
    (``smaug submit-backend`` / ``smaug resume-backend``) which has already exited
    after calling ``sbatch``. Consequently the compute-node process has no memory
    of whether the user asked to *start* or *resume* -- the only channel for that
    intent is the command line baked into the sbatch script.

    To convey that intent we accept a top-level ``--resume`` flag:
    - Present  -> run :func:`resume_main` (attach to an existing run directory).
    - Absent   -> run :func:`main` (start a brand new run).

    The flag is stripped here before delegating, so each of ``main`` /
    ``resume_main`` sees only the arguments its own argparse parser understands.
    This keeps the two parsers independent and preserves full backward
    compatibility: the ``submit-backend`` script (which omits ``--resume``)
    continues to invoke ``main`` exactly as before.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]`` when None).

    Returns:
        Process exit code from the delegated function.
    """
    if argv is None:
        argv = sys.argv[1:]

    # Detect and strip the dispatch-only ``--resume`` flag. We do this manually
    # (rather than via argparse) so the flag never leaks into the sub-parsers of
    # ``main`` / ``resume_main``, which do not declare it.
    if "--resume" in argv:
        remaining = [a for a in argv if a != "--resume"]
        return resume_main(remaining)

    return main(argv)


if __name__ == "__main__":
    sys.exit(_dispatch())
