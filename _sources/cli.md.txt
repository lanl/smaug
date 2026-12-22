# Command-Line Interface

SMAUG installs a `smaug` console script (entry point `smaug.cli:main`) for
running optimization campaigns from the shell. It is designed for use in SLURM
batch scripts and workflow managers. The CLI itself does **not** invoke any LLM.

```bash
smaug --help
```

There are eight subcommands.

## `submit`

Start a new optimization run in the **foreground**.

```bash
smaug submit \
  --toolpack tools.yaml \
  --run-spec opt.yaml \
  [--status-interval SECONDS]
```

| Option | Required | Description |
|--------|----------|-------------|
| `--toolpack` | yes | Path to the toolpack YAML. |
| `--run-spec` | yes | Path to the run-spec YAML. |
| `--status-interval` | no | Seconds between `status.json` writes (defaults to `tick_seconds`). |

## `submit-backend`

Submit the optimization run as a job to a SLURM **backend** (the orchestrator
itself runs under `sbatch`).

```bash
smaug submit-backend \
  --toolpack tools.yaml \
  --run-spec opt.yaml \
  --submit-config submit_opt.yaml
```

| Option | Required | Description |
|--------|----------|-------------|
| `--toolpack` | yes | Path to the toolpack YAML. |
| `--run-spec` | yes | Path to the run-spec YAML. |
| `--submit-config` | yes | Path to `submit_opt.yaml` (SLURM backend config). |

## `resume`

Resume an existing run by attaching to its run directory. Optionally merge an
override run-spec and change the parameter space. See {doc}`resume`.

```bash
smaug resume \
  --toolpack tools.yaml \
  --run-dir ./run_001 \
  [--run-spec override.yaml] \
  [--status-interval SECONDS] \
  [--allow-space-additions] \
  [--allow-space-removals] \
  [--new-param-default 0.5]
```

| Option | Required | Description |
|--------|----------|-------------|
| `--toolpack` | yes | Path to the toolpack YAML. |
| `--run-dir` | yes | Path to the existing run directory. |
| `--run-spec` | no | Optional override run-spec to merge with the saved spec. |
| `--status-interval` | no | Seconds between status writes. |
| `--allow-space-additions` | no | Permit newly added parameters. |
| `--allow-space-removals` | no | Permit removed parameters. |
| `--new-param-default` | no | Normalized default (0..1) for added params. Default `0.5`. |

## `resume-backend`

Resume a run on the SLURM backend.

```bash
smaug resume-backend \
  --toolpack tools.yaml \
  --run-dir ./run_001 \
  [--submit-config submit_opt.yaml] \
  [--run-spec override.yaml] \
  [--allow-space-additions] \
  [--allow-space-removals] \
  [--new-param-default 0.5]
```

If `--submit-config` is omitted, the saved backend config from the run directory
is used.

## `status`

Print the `status.json` snapshot from a run directory.

```bash
smaug status --run-dir ./run_001
```

Fields include `run_id`, `setup_tool_name`, `goal`, `total_evals`, `completed`,
`in_flight`, `best_metric`, `best_params`, `done`, and `error`.

## `logs`

Print (and optionally follow) the `events.log` for a run.

```bash
smaug logs --run-dir ./run_001 [--follow]
```

## `stop`

Request a graceful stop by writing a `stop.flag` file in the run directory. The
runner detects it on its next tick, cancels the orchestration loop, optionally
cancels in-flight jobs, updates `status.json`, and exits.

```bash
smaug stop --run-dir ./run_001 [--cancel-sim-jobs]
```

## `export-csv`

Export the parameters and metric values of completed trials to CSV.

```bash
# Write to <run-dir>/metrics.csv
smaug export-csv --run-dir ./run_001

# Write to an explicit path
smaug export-csv --run-dir ./run_001 --out ./results/metrics.csv
```

The CSV columns are `job_id`, the sorted union of parameter keys, and `metric`.
Trials without a finite metric (for example, failures) leave the `metric` cell
blank.

:::{tip}
For a richer natural-language analysis of a run (progress, failures,
boundary-sticking, confidence, next steps), use an agentic harness with the
`smaug-run-analysis` skill rather than the CLI.
:::

## `diagnose`

Evaluate the **Bayesian-optimization health** of a run: fitted lengthscales,
exploration/exploitation balance, posterior-uncertainty collapse, numerical
conditioning, noise floor, and failure-region feedback. Each finding maps to a
concrete, exposed `optimizer:` knob and a direction to turn it.

```bash
# Human-readable report to stdout
smaug diagnose --run-dir ./run_001

# Structured JSON (for tools/skills)
smaug diagnose --run-dir ./run_001 --json

# Write the report to a file
smaug diagnose --run-dir ./run_001 --out ./results/bo_health.txt
```

`diagnose` reads `bo_diagnostics.json` (written iteratively by the orchestrator,
alongside `status.json` / `job_registry.json` / `run_spec.json`) plus the run's
state files. When `bo_diagnostics.json` is absent (legacy or aborted-early
runs), the report degrades gracefully to data-only signals and says so
explicitly — resume the run to enable GP-aware health analysis.

Persistence of `bo_diagnostics.json` is controlled by the optional
`diagnostics:` run-spec block (validated like `optimizer:`; omission = defaults):

```yaml
diagnostics:
  enabled: true            # capture + persist per-tick diagnostics
  max_ticks_retained: 500  # backstop cap on retained records
  downsample_factor: 2     # downsample older records when the cap binds (>= 2)
```

:::{tip}
For a narrative, physicist-friendly BO-health report with prioritized knob
recommendations, use an agentic harness with the `smaug-bo-health` skill, which
consumes `smaug diagnose --json`.
:::
