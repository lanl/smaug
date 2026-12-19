"""SLURM sbatch script generation for SMAUG optimization backend submission.

This module provides functionality to:
1. Load and validate submit_opt.yaml configuration files
2. Generate sbatch scripts that launch the SMAUG optimization runner
"""

import os
import sys
import yaml


def load_submit_config(path: str) -> dict:
    """Load and validate submit_opt.yaml.

    Args:
        path: Path to submit_opt.yaml

    Returns:
        Validated configuration dict

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the YAML is invalid or missing required fields
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"submit_opt.yaml not found: {path}")

    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if not isinstance(config, dict):
        raise ValueError("submit_opt.yaml must be a mapping at the top level")

    # Check version
    version = config.get("version", 1)
    if version != 1:
        raise ValueError(f"Unsupported submit_opt.yaml version: {version}")

    # Validate required fields
    required_fields = ["partition", "time"]
    for field in required_fields:
        if field not in config:
            raise ValueError(f"Required field '{field}' missing from submit_opt.yaml")

    # Validate time format (basic check)
    time_val = config["time"]
    if not isinstance(time_val, str):
        raise ValueError("'time' must be a string (e.g., '72:00:00')")

    # Set defaults for optional fields
    defaults = {
        "nodes": 1,
        "ntasks_per_node": 1,
        "cpus_per_task": 1,
        "job_name": None,  # Will be auto-generated from run_prefix
        "signal": "SIGUSR1@60",
        "output_pattern": "orchestrator_%j.out",
        "error_pattern": "orchestrator_%j.err",
        "python_executable": sys.executable,
        "conda_env": None,
        "module_loads": [],
        "env_vars": {"PYTHONUNBUFFERED": "1"},
        "account": None,
        "reservation": None,
        "qos": None,
        "constraint": None,
        "mail_type": None,
        "mail_user": None,
    }

    # Merge defaults with provided config
    for key, default_val in defaults.items():
        if key not in config:
            config[key] = default_val

    # An optional list/mapping key left empty in YAML (e.g. ``module_loads:``
    # followed only by commented-out items, as in the shipped examples) parses
    # as null. Treat that as "none" rather than rejecting it as the wrong type.
    for key, empty in (("module_loads", []), ("env_vars", {})):
        if config[key] is None:
            config[key] = empty

    # Validate types
    if not isinstance(config["nodes"], int) or config["nodes"] < 1:
        raise ValueError("'nodes' must be a positive integer")
    if not isinstance(config["ntasks_per_node"], int) or config["ntasks_per_node"] < 1:
        raise ValueError("'ntasks_per_node' must be a positive integer")
    if not isinstance(config["cpus_per_task"], int) or config["cpus_per_task"] < 1:
        raise ValueError("'cpus_per_task' must be a positive integer")
    if not isinstance(config["module_loads"], list):
        raise ValueError("'module_loads' must be a list")
    if not isinstance(config["env_vars"], dict):
        raise ValueError("'env_vars' must be a dictionary")
    if config["conda_env"] is not None and not isinstance(config["conda_env"], str):
        raise ValueError("'conda_env' must be a string or null")
    py_exec = config["python_executable"]
    if py_exec is not None and not isinstance(py_exec, str):
        raise ValueError("'python_executable' must be a string or null")

    return config


def generate_sbatch_script(
    toolpack_path: str,
    run_spec_path: str | None,
    submit_config: dict,
    run_dir: str,
    tick_seconds: float = 15.0,
    run_prefix: str = "async_opt",
    resume: bool = False,
    space_change_policy: dict | None = None,
) -> str:
    """Generate sbatch script content from submit_opt.yaml config.

    The generated script launches the orchestrator on the SLURM backend via
    ``python -m smaug.orchestrator.optimize_runner``. Two invocation modes are
    supported and selected by the ``resume`` flag:

    - Start (resume=False): launches a brand-new optimization run. Requires
      ``run_spec_path``.
    - Resume (resume=True): re-attaches to the existing run in ``run_dir`` by
      passing the top-level ``--resume`` dispatch flag (see
      ``optimize_runner._dispatch``), which routes the compute-node process to
      ``resume_main`` instead of ``main``. ``run_spec_path`` is optional here and
      is only emitted when the user supplies an override spec; without it,
      ``resume_main`` loads the saved ``run_spec.json`` from ``run_dir``.

    Args:
        toolpack_path: Absolute path to toolpack YAML
        run_spec_path: Absolute path to run-spec YAML. May be None only when
            resume=True and no override spec was supplied.
        submit_config: Dict from load_submit_config()
        run_dir: Directory where script will run (for output/error paths)
        tick_seconds: Status write interval (from run_spec)
        run_prefix: Run prefix for auto-generating job name
        resume: If True, emit a resume invocation (adds the ``--resume`` dispatch
            flag and any space-change policy flags). Defaults to False (fresh run).
        space_change_policy: Optional dict with keys ``allow_additions`` (bool),
            ``allow_removals`` (bool), and ``new_param_default`` (float). Only
            consulted when resume=True; these are forwarded to ``resume_main`` so
            the compute-node process applies the same parameter-space policy the
            user selected on the frontend.

    Returns:
        String content of the sbatch script

    Raises:
        ValueError: If run_spec_path is None while resume is False (a fresh run
            always needs a run-spec).
    """
    # A fresh run cannot proceed without a run-spec; fail early with a clear
    # message rather than emitting a broken sbatch command line.
    if not resume and run_spec_path is None:
        raise ValueError("run_spec_path is required when resume=False")
    # Build SBATCH directives
    sbatch_lines = [
        "#!/bin/bash",
        f"#SBATCH --partition={submit_config['partition']}",
        f"#SBATCH --time={submit_config['time']}",
        f"#SBATCH --nodes={submit_config['nodes']}",
        f"#SBATCH --ntasks-per-node={submit_config['ntasks_per_node']}",
        f"#SBATCH --cpus-per-task={submit_config['cpus_per_task']}",
    ]

    # Job name - use provided or auto-generate
    job_name = submit_config.get("job_name") or f"smaug-opt-{run_prefix}"
    sbatch_lines.append(f"#SBATCH --job-name={job_name}")

    # Optional SLURM directives
    if submit_config.get("account"):
        sbatch_lines.append(f"#SBATCH --account={submit_config['account']}")
    if submit_config.get("reservation"):
        sbatch_lines.append(f"#SBATCH --reservation={submit_config['reservation']}")
    if submit_config.get("qos"):
        sbatch_lines.append(f"#SBATCH --qos={submit_config['qos']}")
    if submit_config.get("constraint"):
        sbatch_lines.append(f"#SBATCH --constraint={submit_config['constraint']}")

    # Output/error paths
    output_pattern = submit_config.get("output_pattern", "orchestrator_%j.out")
    error_pattern = submit_config.get("error_pattern", "orchestrator_%j.err")
    output_path = os.path.join(run_dir, output_pattern)
    error_path = os.path.join(run_dir, error_pattern)
    sbatch_lines.append(f"#SBATCH --output={output_path}")
    sbatch_lines.append(f"#SBATCH --error={error_path}")

    # Signal for graceful shutdown
    signal = submit_config.get("signal", "SIGUSR1@60")
    sbatch_lines.append(f"#SBATCH --signal={signal}")

    # Email notifications
    if submit_config.get("mail_type"):
        sbatch_lines.append(f"#SBATCH --mail-type={submit_config['mail_type']}")
    if submit_config.get("mail_user"):
        sbatch_lines.append(f"#SBATCH --mail-user={submit_config['mail_user']}")

    sbatch_lines.append("")  # Blank line

    # Module loads
    module_loads = submit_config.get("module_loads", [])
    if module_loads:
        sbatch_lines.append("# Module loads")
        for module in module_loads:
            sbatch_lines.append(f"module load {module}")
        sbatch_lines.append("")

    # Conda activation
    conda_env = submit_config.get("conda_env")
    if conda_env:
        sbatch_lines.append("# Conda environment activation")
        sbatch_lines.append(f"conda activate {conda_env}")
        sbatch_lines.append("")

    # Environment variables
    env_vars = submit_config.get("env_vars", {})
    if env_vars:
        sbatch_lines.append("# Environment variables")
        for key, value in env_vars.items():
            sbatch_lines.append(f"export {key}={value}")
        sbatch_lines.append("")

    # Change to run directory
    sbatch_lines.append(f"cd {run_dir}")
    sbatch_lines.append("")

    # Run the optimizer
    python_executable = submit_config.get("python_executable", sys.executable)
    sbatch_lines.append(f"{python_executable} -m smaug.orchestrator.optimize_runner \\")

    if resume:
        # Top-level dispatch flag: routes the compute-node process to
        # resume_main() (see optimize_runner._dispatch). Without this flag the
        # module always starts a brand-new run.
        sbatch_lines.append("    --resume \\")

    sbatch_lines.append(f"    --toolpack {toolpack_path} \\")

    if resume:
        # For resume, the run directory is the source of truth: resume_main loads
        # the saved run_spec.json from here and reconstructs prior trial state.
        sbatch_lines.append(f"    --run-dir {run_dir} \\")

        # An override run-spec is optional on resume. Only emit --run-spec when
        # the user actually supplied one; otherwise resume_main uses the saved
        # base spec in run_dir.
        if run_spec_path:
            sbatch_lines.append(f"    --run-spec {run_spec_path} \\")

        # Forward the parameter-space change policy the user chose on the
        # frontend so the backend applies identical rules when merging any
        # override spec. These flags are consumed by resume_main's argparse.
        policy = space_change_policy or {}
        if policy.get("allow_additions"):
            sbatch_lines.append("    --allow-space-additions \\")
        if policy.get("allow_removals"):
            sbatch_lines.append("    --allow-space-removals \\")
        # new_param_default has a sensible default in resume_main; only emit it
        # when explicitly provided to keep the generated script minimal.
        if policy.get("new_param_default") is not None:
            new_default = policy["new_param_default"]
            sbatch_lines.append(f"    --new-param-default {new_default} \\")

        # Status cadence is the final (no trailing backslash) argument.
        sbatch_lines.append(f"    --status-interval {tick_seconds}")
    else:
        # Fresh-run invocation (unchanged behavior): main() creates/uses the
        # pre-created run directory and starts optimization from scratch.
        sbatch_lines.append(f"    --run-spec {run_spec_path} \\")
        sbatch_lines.append(f"    --run-dir {run_dir} \\")
        sbatch_lines.append(f"    --status-interval {tick_seconds}")

    return "\n".join(sbatch_lines)
