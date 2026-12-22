# Resuming Runs

SMAUG persists all optimization state to disk so interrupted campaigns can be
resumed. A run directory contains everything needed to continue: the saved
run-spec, the job registry, the current status, and the event log.

## Basic resume

```bash
smaug resume \
  --toolpack my_tools.yaml \
  --run-dir <workspace>/<run_id>
```

This attaches to the existing run directory and continues the orchestration loop
from where it left off. Already-completed trials are loaded and are not
re-attempted; recorded failures are likewise not retried.

## Resuming with parameter-space changes

You may resume with a modified parameter space by supplying an override run-spec
and the appropriate permission flags:

```bash
smaug resume \
  --toolpack my_tools.yaml \
  --run-dir <workspace>/<run_id> \
  --run-spec override.resume.yaml \
  --allow-space-additions \
  --allow-space-removals \
  --new-param-default 0.5
```

| Flag | Effect |
|------|--------|
| `--run-spec` | Override run-spec merged with the saved spec. |
| `--allow-space-additions` | Permit parameters that were not in the original space. |
| `--allow-space-removals` | Permit dropping parameters from the original space. |
| `--new-param-default` | Normalized default (0..1) assigned to newly added parameters for existing trials. |

Under the hood the CLI merges specs with `AsyncSimOptAgent.merge_run_specs` and
applies the changes through `resume_run`. The space-change policy governs how
existing trial coordinates are re-encoded when parameters are added, removed, or
have their bounds changed.

### Common space changes

An override run-spec can:

- **change bounds** for existing parameters;
- **fix a parameter** to a single value (set `low == high`);
- **add** new parameters (with `--allow-space-additions`);
- **remove** parameters (with `--allow-space-removals`); and
- **increase `total_evals`** to continue optimizing.

See `examples/toy_cli/branin_override.resume.yaml` for a worked override spec.

## Resuming on the SLURM backend

To resume a run whose orchestrator runs under `sbatch`:

```bash
smaug resume-backend \
  --toolpack my_tools.yaml \
  --run-dir <workspace>/<run_id> \
  [--submit-config submit_opt.yaml]
```

If `--submit-config` is omitted, the backend configuration saved in the run
directory is reused.

## Run-directory artifacts

| File | Purpose |
|------|---------|
| `run_spec.json` | The saved run specification (used for resume). |
| `job_registry.json` | Job state: parameters, metrics, statuses, timestamps. |
| `status.json` | Current status snapshot (best params/metric, counts, done/error). |
| `events.log` | Timestamped event log (run start/stop, stop requests). |
| `toolpack.resolved.json` | Record of the resolved toolpack input. |
| `metrics.csv` | Params/metrics export, written by `smaug export-csv`. |
