"""Commandline interface for optimization orchestrator.

Subcommands:

- submit: start an optimization run (foreground) using a toolpack + run spec.
- submit-backend: submit the run to a SLURM backend (orchestrator runs under
  ``sbatch``).
- resume: resume an interrupted run, optionally changing the parameter space.
- resume-backend: resume a run on the SLURM backend.
- status: print status.json from a run directory.
- logs: print events.log from a run directory (optionally follow).
- stop: request the runner to stop (optionally cancel outstanding sim jobs).
- export-csv: export completed-trial parameters and metrics to CSV.
- diagnose: analyze BO health (lengthscales, exploration/exploitation balance,
  conditioning) from bo_diagnostics.json and map findings to optimizer knobs.

Examples::

    smaug submit --toolpack examples/toy_cli/branin.toolpack.yaml \
                 --run-spec examples/toy_cli/branin.run.yaml
    smaug status --run-dir <path-to-run-dir>
    smaug logs --run-dir <path-to-run-dir> --follow
    smaug stop --run-dir <path-to-run-dir> --cancel-sim-jobs

Note:
    ``submit`` runs the orchestrator in the foreground. To run detached, use
    your shell job control (e.g., add ``&``) or use ``submit-backend`` to run
    it under SLURM with ``sbatch``.
"""

import os
import json
import time
import argparse
import subprocess
import re

from smaug.orchestrator import optimize_runner
from smaug.orchestrator.sbatch_generator import (
    load_submit_config,
    generate_sbatch_script,
)
from smaug.toolpack import load_toolpack
from smaug.reporting.csv_export import export_params_metrics_csv
from smaug.reporting.bo_health import build_bo_health_report, render_report_text


def cmd_submit(ns: argparse.Namespace) -> int:
    """Submission command function."""
    args = ["--toolpack", ns.toolpack, "--run-spec", ns.run_spec]
    if ns.status_interval is not None:
        args += ["--status-interval", str(ns.status_interval)]
    return optimize_runner.main(args)


def parse_sbatch_output(output: str) -> str:
    """Parse SLURM job ID from sbatch output.

    Args:
        output: stdout from sbatch command

    Returns:
        Job ID as string

    Raises:
        ValueError: If job ID cannot be parsed
    """
    # Expected format: "Submitted batch job 123456"
    match = re.search(r"Submitted batch job (\d+)", output)
    if match:
        return match.group(1)
    raise ValueError(f"Could not parse job ID from sbatch output: {output}")


def cmd_submit_backend(ns: argparse.Namespace) -> int:
    """Submit optimization job to SLURM backend."""
    # Load all three YAML files
    try:
        tp = load_toolpack(os.path.abspath(ns.toolpack))
    except Exception as e:
        print(f"Error loading toolpack: {e}")
        return 2

    try:
        rs = optimize_runner.load_run_spec(os.path.abspath(ns.run_spec))
    except Exception as e:
        print(f"Error loading run-spec: {e}")
        return 2

    try:
        submit_config = load_submit_config(os.path.abspath(ns.submit_config))
    except Exception as e:
        print(f"Error loading submit-config: {e}")
        return 2

    # Extract parameters
    run_prefix = rs.get("run_prefix", "async_opt")
    # Validate the raw value before converting: str(None) would turn a missing
    # key into the truthy string "None" and skip this check.
    raw_setup_tool = rs.get("setup_tool_name")
    if not isinstance(raw_setup_tool, str) or not raw_setup_tool.strip():
        print("Error: run spec missing 'setup_tool_name'")
        return 2
    setup_tool_name = raw_setup_tool.strip()
    tick_seconds = float(rs.get("tick_seconds", 15.0))

    # Prepare run directory (creates it, writes configs)
    try:
        run_dir, _ = optimize_runner.prepare_run_directory(
            workspace=tp.workspace,
            run_prefix=run_prefix,
            setup_tool_name=setup_tool_name,
            toolpack_raw=tp.raw,
            run_spec=rs,
        )
    except Exception as e:
        print(f"Error preparing run directory: {e}")
        return 3

    # Generate sbatch script
    try:
        script_content = generate_sbatch_script(
            toolpack_path=os.path.abspath(ns.toolpack),
            run_spec_path=os.path.abspath(ns.run_spec),
            submit_config=submit_config,
            run_dir=run_dir,
            tick_seconds=tick_seconds,
            run_prefix=run_prefix,
        )
    except Exception as e:
        print(f"Error generating sbatch script: {e}")
        return 3

    # Write script to run_dir/orchestrator.sbatch
    script_path = os.path.join(run_dir, "orchestrator.sbatch")
    try:
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_content)
        os.chmod(script_path, 0o755)  # Make executable
    except Exception as e:
        print(f"Error writing sbatch script: {e}")
        return 3

    # Submit via sbatch
    try:
        result = subprocess.run(
            ["sbatch", script_path],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"Error submitting job: {e.stderr}")
        return 4
    except FileNotFoundError:
        print("Error: 'sbatch' command not found. Is SLURM installed?")
        return 4

    # Parse job ID from "Submitted batch job 123456"
    try:
        job_id = parse_sbatch_output(result.stdout)
    except ValueError as e:
        print(f"Warning: {e}")
        print(f"sbatch output: {result.stdout}")
        job_id = "unknown"

    print(f"Submitted orchestrator as SLURM job {job_id}")
    print(f"Run directory: {run_dir}")
    print(f"Sbatch script: {script_path}")
    print(f"Track with: smaug status --run-dir {run_dir}")
    print(f"Logs: smaug logs --run-dir {run_dir} --follow")

    # Write job_id to run_dir/orchestrator_job_id.txt
    try:
        orchestrator_jobID_path = os.path.join(run_dir, "orchestrator_job_id.txt")
        with open(orchestrator_jobID_path, "w", encoding="utf-8") as f:
            f.write(job_id)
    except Exception as e:
        print(f"Warning: Could not write orchestrator_job_id.txt: {e}")

    # Write submit_config to run_dir for traceability
    try:
        submit_config_path = os.path.join(run_dir, "submit_config.json")
        with open(submit_config_path, "w", encoding="utf-8") as f:
            json.dump(submit_config, f, indent=2)
    except Exception as e:
        print(f"Warning: Could not write submit_config.json: {e}")

    return 0


def cmd_resume_backend(ns: argparse.Namespace) -> int:
    """Resume optimization job on SLURM backend.

    Frontend (login-node) counterpart to ``cmd_resume``. Rather than running the
    resume in the foreground, this generates a fresh sbatch script that, when run
    on the compute node, re-attaches to the existing run directory and continues
    optimization from the saved state.

    Design notes for future developers:

    - The generated script invokes ``optimize_runner`` with the top-level
      ``--resume`` dispatch flag so the compute-node process routes to
      ``resume_main`` (not ``main``). See ``optimize_runner._dispatch``.
    - We validate any requested parameter-space change *here* (fail-fast) before
      submitting to SLURM, so the user gets immediate feedback instead of
      discovering an invalid space edit only after the batch job starts and
      fails. The authoritative merge/validation still runs again inside
      ``resume_main`` on the compute node; this early check simply mirrors it.
    """
    run_dir = os.path.abspath(ns.run_dir)

    # Validate run directory exists
    if not os.path.isdir(run_dir):
        print(f"Run directory not found: {run_dir}")
        return 2

    # Load toolpack. We keep the resolved agent around so we can reuse the
    # existing, well-tested merge/validation logic (merge_run_specs) for the
    # fail-fast space-change check below.
    try:
        tp = load_toolpack(os.path.abspath(ns.toolpack))
    except Exception as e:
        print(f"Error loading toolpack: {e}")
        return 2

    # Load submit_config: use provided or load from run_dir
    if ns.submit_config:
        try:
            submit_config = load_submit_config(os.path.abspath(ns.submit_config))
        except Exception as e:
            print(f"Error loading submit-config: {e}")
            return 2
    else:
        # Try to load saved submit_config.json from run_dir
        saved_config_path = os.path.join(run_dir, "submit_config.json")
        if not os.path.exists(saved_config_path):
            print(f"Error: No submit_config.json found in {run_dir}")
            print("Please provide --submit-config argument")
            return 2
        try:
            with open(saved_config_path, encoding="utf-8") as f:
                submit_config = json.load(f)
        except Exception as e:
            print(f"Error loading saved submit_config.json: {e}")
            return 2

    # Load base run spec from run directory
    base_spec_path = os.path.join(run_dir, "run_spec.json")
    if not os.path.exists(base_spec_path):
        print(f"Error: run_spec.json not found in {run_dir}")
        return 2

    try:
        base_spec = optimize_runner.load_run_spec(base_spec_path)
    except Exception as e:
        print(f"Error loading base run_spec.json: {e}")
        return 2

    # Load override spec if provided
    override_spec = None
    if ns.run_spec:
        try:
            override_spec = optimize_runner.load_run_spec(os.path.abspath(ns.run_spec))
        except Exception as e:
            print(f"Error loading override run-spec: {e}")
            return 2

    # Build the space-change policy from the CLI flags. This is the SAME policy
    # that will be forwarded (as sbatch flags) to resume_main on the compute
    # node, so validating with it here guarantees the frontend and backend agree.
    from smaug.agents.async_simoptagent import (
        AsyncSimOptAgent,
        SpaceChangePolicy,
    )

    if not (0.0 <= float(ns.new_param_default) <= 1.0):
        print("--new-param-default must be between 0.0 and 1.0")
        return 2

    policy = SpaceChangePolicy(
        allow_additions=bool(ns.allow_space_additions),
        allow_removals=bool(ns.allow_space_removals),
        default_new_param_normalized=float(ns.new_param_default),
    )

    # Fail-fast validation: reuse the existing merge_run_specs logic to confirm
    # the requested space changes are permitted by the policy before we bother
    # generating and submitting an sbatch job. We build a lightweight agent from
    # the already-loaded toolpack (mirroring resume_main) so we exercise the same
    # code path the backend will use.
    try:
        sim_agent = tp.create_async_simagent()
        validation_agent = AsyncSimOptAgent(
            workspace=tp.workspace,
            sim_agent=sim_agent,
            override_subagent_workspaces=False,
        )
        merged_spec = validation_agent.merge_run_specs(base_spec, override_spec, policy)
    except ValueError as e:
        # Policy violation (e.g., disallowed additions/removals). Surface the
        # precise reason so the user can add the appropriate --allow-* flag.
        print(f"Error: invalid parameter-space change on resume: {e}")
        return 3
    except Exception as e:
        print(f"Error validating resume run-spec: {e}")
        return 3

    # Extract parameters for script generation from the merged spec so the
    # generated job name / cadence reflect any overrides the user supplied.
    run_prefix = merged_spec.get("run_prefix", "async_opt")
    tick_seconds = float(merged_spec.get("tick_seconds", 15.0))

    # Generate new sbatch script in resume mode. Pass run_spec_path only when an
    # override was supplied; otherwise resume_main loads the saved base spec.
    try:
        rs_path = os.path.abspath(ns.run_spec) if ns.run_spec else None
        script_content = generate_sbatch_script(
            toolpack_path=os.path.abspath(ns.toolpack),
            run_spec_path=rs_path,
            submit_config=submit_config,
            run_dir=run_dir,
            tick_seconds=tick_seconds,
            run_prefix=run_prefix,
            resume=True,
            space_change_policy={
                "allow_additions": bool(ns.allow_space_additions),
                "allow_removals": bool(ns.allow_space_removals),
                "new_param_default": float(ns.new_param_default),
            },
        )
    except Exception as e:
        print(f"Error generating sbatch script: {e}")
        return 3

    # Write script to run_dir/orchestrator_resume.sbatch
    script_path = os.path.join(run_dir, "orchestrator_resume.sbatch")
    try:
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_content)
        os.chmod(script_path, 0o755)  # Make executable
    except Exception as e:
        print(f"Error writing sbatch script: {e}")
        return 3

    # Submit via sbatch
    try:
        result = subprocess.run(
            ["sbatch", script_path],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"Error submitting job: {e.stderr}")
        return 4
    except FileNotFoundError:
        print("Error: 'sbatch' command not found. Is SLURM installed?")
        return 4

    # Parse job ID
    try:
        job_id = parse_sbatch_output(result.stdout)
    except ValueError as e:
        print(f"Warning: {e}")
        print(f"sbatch output: {result.stdout}")
        job_id = "unknown"

    print(f"Resumed orchestrator as SLURM job {job_id}")
    print(f"Run directory: {run_dir}")
    print(f"Sbatch script: {script_path}")
    print(f"Track with: smaug status --run-dir {run_dir}")
    print(f"Logs: smaug logs --run-dir {run_dir} --follow")

    # Write job_id to run_dir/orchestrator_resume_job_id.txt
    try:
        resume_jobID_path = os.path.join(run_dir, "orchestrator_resume_job_id.txt")
        with open(resume_jobID_path, "w", encoding="utf-8") as f:
            f.write(job_id)
    except Exception as e:
        print(f"Warning: Could not write orchestrator_resume_job_id.txt: {e}")

    # Update submit_config in run_dir if a new one was provided
    if ns.submit_config:
        try:
            submit_json_path = os.path.join(run_dir, "submit_config.json")
            with open(submit_json_path, "w", encoding="utf-8") as f:
                json.dump(submit_config, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not update submit_config.json: {e}")

    return 0


def cmd_resume(ns: argparse.Namespace) -> int:
    """Resume command function.

    Builds an argument list from the parsed namespace and delegates to
    :func:`smaug.orchestrator.optimize_runner.resume_main` which performs the
    resume workflow. Flags control space-change policy behavior and status
    cadence.
    """
    args: list[str] = ["--toolpack", ns.toolpack, "--run-dir", ns.run_dir]

    if getattr(ns, "run_spec", None):
        args += ["--run-spec", ns.run_spec]

    if ns.status_interval is not None:
        args += ["--status-interval", str(ns.status_interval)]

    if getattr(ns, "allow_space_additions", False):
        args.append("--allow-space-additions")
    if getattr(ns, "allow_space_removals", False):
        args.append("--allow-space-removals")

    # new_param_default may be provided; always include the flag with a string
    # representation so resume_main can validate the range.
    if getattr(ns, "new_param_default", None) is not None:
        args += ["--new-param-default", str(ns.new_param_default)]

    return optimize_runner.resume_main(args)


def _load_json(path: str) -> object:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cmd_status(ns: argparse.Namespace) -> int:
    """Status command function."""
    run_dir = os.path.abspath(ns.run_dir)
    status_path = os.path.join(run_dir, "status.json")
    if not os.path.exists(status_path):
        print(f"status.json not found in {run_dir}")
        return 2
    try:
        data = _load_json(status_path)
        print(json.dumps(data, indent=2))
        return 0
    except Exception as e:
        print(f"Error reading status.json: {e}")
        return 3


def cmd_logs(ns: argparse.Namespace) -> int:
    """Log monitoring function."""
    run_dir = os.path.abspath(ns.run_dir)
    log_path = os.path.join(run_dir, "events.log")
    if not os.path.exists(log_path):
        print(f"events.log not found in {run_dir}")
        return 2

    try:
        with open(log_path, encoding="utf-8") as f:
            # Print current contents
            for line in f:
                print(line.rstrip())

            if ns.follow:
                # Follow new lines
                while True:
                    where = f.tell()
                    line = f.readline()
                    if not line:
                        time.sleep(1.0)
                        f.seek(where)
                    else:
                        print(line.rstrip())
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        print(f"Error reading events.log: {e}")
        return 3


def cmd_stop(ns: argparse.Namespace) -> int:
    """Optimization cancellation function."""
    run_dir = os.path.abspath(ns.run_dir)
    if not os.path.isdir(run_dir):
        print(f"Run directory not found: {run_dir}")
        return 2

    stop_flag = os.path.join(run_dir, "stop.flag")
    # A user-initiated stop records cancel_reason="user" so the orchestrator
    # (and resume logic) know these jobs were killed on purpose and should NOT
    # be auto-resubmitted on resume. This distinguishes it from the signal-
    # driven walltime shutdown, which uses "orchestrator_walltime".
    payload = {"cancel_jobs": bool(ns.cancel_sim_jobs), "cancel_reason": "user"}
    try:
        with open(stop_flag, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        print(f"Stop requested. cancel_jobs={payload['cancel_jobs']} | flag={stop_flag}")
        print("The runner will detect this and stop on its next tick.")
        return 0
    except Exception as e:
        print(f"Error writing stop flag: {e}")
        return 3


def _check_run_dir(run_dir: str) -> bool:
    ok = os.path.isdir(run_dir)
    if not ok:
        print(f"Run directory not found: {run_dir}")
        return False
    return True


def cmd_export_csv(ns: argparse.Namespace) -> int:
    """Export a CSV of parameters and metric values for a run directory."""
    run_dir = os.path.abspath(ns.run_dir)
    if not _check_run_dir(run_dir):
        return 2

    out_path = os.path.abspath(ns.out) if getattr(ns, "out", None) else None
    try:
        csv_path = export_params_metrics_csv(run_dir, out_path)
        print(f"Wrote CSV of params/metrics to: {csv_path}")
        return 0
    except FileNotFoundError as e:
        print(f"job_registry.json not found: {e}")
        return 2
    except Exception as e:
        print(f"Error writing CSV: {e}")
        return 3


def cmd_diagnose(ns: argparse.Namespace) -> int:
    """Analyze BO health for a run directory and print/write the report.

    Reads ``bo_diagnostics.json`` (plus ``run_spec.json`` / ``job_registry.json``)
    from the run directory, computes the health diagnostics, and renders the
    report as text (default) or structured JSON (``--json``). Follows the
    :func:`cmd_export_csv` pattern.
    """
    run_dir = os.path.abspath(ns.run_dir)
    if not _check_run_dir(run_dir):
        return 2

    try:
        report = build_bo_health_report(run_dir)
    except Exception as e:
        print(f"Error building BO health report: {e}")
        return 3

    if bool(getattr(ns, "json", False)):
        content = json.dumps(report.to_dict(), indent=2)
    else:
        content = render_report_text(report)

    out = getattr(ns, "out", None)
    if out:
        out_path = os.path.abspath(out)
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"Wrote BO health report to: {out_path}")
        except Exception as e:
            print(f"Error writing report: {e}")
            return 3
    else:
        print(content)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI argument parser generation."""
    p = argparse.ArgumentParser(prog="smaug", description="SMAUG CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    # submit
    p_submit = sub.add_parser("submit", help="Start an optimization run (foreground)")
    p_submit.add_argument("--toolpack", required=True, help="Path to toolpack YAML")
    p_submit.add_argument("--run-spec", required=True, help="Path to run spec YAML")
    p_submit.add_argument(
        "--status-interval",
        type=float,
        default=None,
        help="Seconds between status writes (defaults to tick_seconds)",
    )
    p_submit.set_defaults(func=cmd_submit)

    # submit-backend
    p_submit_backend = sub.add_parser(
        "submit-backend",
        help="Submit optimization job to SLURM backend",
    )
    p_submit_backend.add_argument(
        "--toolpack",
        required=True,
        help="Path to toolpack YAML",
    )
    p_submit_backend.add_argument(
        "--run-spec",
        required=True,
        help="Path to run spec YAML",
    )
    p_submit_backend.add_argument(
        "--submit-config",
        required=True,
        help="Path to submit_opt.yaml (SLURM backend config)",
    )
    p_submit_backend.set_defaults(func=cmd_submit_backend)

    # resume
    p_resume = sub.add_parser(
        "resume",
        help="Resume an existing optimization run (attach to run dir)",
    )
    p_resume.add_argument("--toolpack", required=True, help="Path to toolpack YAML")
    p_resume.add_argument("--run-dir", required=True, help="Path to run directory")
    p_resume.add_argument(
        "--run-spec",
        required=False,
        help="Optional override run-spec YAML to merge with saved spec",
    )
    p_resume.add_argument(
        "--status-interval",
        type=float,
        default=None,
        help="Seconds between status writes (defaults to tick_seconds)",
    )
    p_resume.add_argument(
        "--allow-space-additions",
        action="store_true",
        help="Allow added parameters when resuming",
    )
    p_resume.add_argument(
        "--allow-space-removals",
        action="store_true",
        help="Allow removed parameters when resuming",
    )
    p_resume.add_argument(
        "--new-param-default",
        type=float,
        default=0.5,
        help="Default normalized value for newly added params (0..1)",
    )
    p_resume.set_defaults(func=cmd_resume)

    # resume-backend
    p_resume_backend = sub.add_parser(
        "resume-backend",
        help="Resume optimization job on SLURM backend",
    )
    p_resume_backend.add_argument(
        "--toolpack",
        required=True,
        help="Path to toolpack YAML",
    )
    p_resume_backend.add_argument(
        "--run-dir",
        required=True,
        help="Path to run directory",
    )
    p_resume_backend.add_argument(
        "--submit-config",
        required=False,
        help="Path to submit_opt.yaml (default: use saved config from run_dir)",
    )
    p_resume_backend.add_argument(
        "--run-spec",
        required=False,
        help="Optional override run-spec YAML to merge with saved spec",
    )
    p_resume_backend.add_argument(
        "--allow-space-additions",
        action="store_true",
        help="Allow added parameters when resuming",
    )
    p_resume_backend.add_argument(
        "--allow-space-removals",
        action="store_true",
        help="Allow removed parameters when resuming",
    )
    p_resume_backend.add_argument(
        "--new-param-default",
        type=float,
        default=0.5,
        help="Default normalized value for newly added params (0..1)",
    )
    p_resume_backend.set_defaults(func=cmd_resume_backend)

    # status
    p_status = sub.add_parser("status", help="Print status.json from a run dir")
    p_status.add_argument("--run-dir", required=True, help="Path to run directory")
    p_status.set_defaults(func=cmd_status)

    # logs
    p_logs = sub.add_parser("logs", help="Print events.log (optionally follow)")
    p_logs.add_argument("--run-dir", required=True, help="Path to run directory")
    p_logs.add_argument("--follow", action="store_true", help="Follow log output")
    p_logs.set_defaults(func=cmd_logs)

    # stop
    p_stop = sub.add_parser("stop", help="Request stop for a run (writes stop.flag)")
    p_stop.add_argument("--run-dir", required=True, help="Path to run directory")
    p_stop.add_argument(
        "--cancel-sim-jobs",
        action="store_true",
        help="Also request cancellation of outstanding sim jobs",
    )
    p_stop.set_defaults(func=cmd_stop)

    # export-csv
    p_export = sub.add_parser(
        "export-csv",
        help="Export CSV of params and metrics from a run directory",
    )
    p_export.add_argument("--run-dir", required=True, help="Path to run directory")
    p_export.add_argument(
        "--out",
        default=None,
        help="Output CSV path (defaults to <run-dir>/metrics.csv)",
    )
    p_export.set_defaults(func=cmd_export_csv)

    # diagnose
    p_diagnose = sub.add_parser(
        "diagnose",
        help="Analyze BO health (lengthscales, exploration, conditioning)",
    )
    p_diagnose.add_argument("--run-dir", required=True, help="Path to run directory")
    p_diagnose.add_argument(
        "--out",
        default=None,
        help="Write the report to this path instead of stdout",
    )
    p_diagnose.add_argument(
        "--json",
        action="store_true",
        help="Emit the structured BoHealthReport as JSON (for skills/tools)",
    )
    p_diagnose.set_defaults(func=cmd_diagnose)

    return p


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run program."""
    parser = build_parser()
    ns = parser.parse_args(argv)
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())
