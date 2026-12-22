# Examples

The `examples/` directory contains complete, runnable optimization setups. Each
example provides a toolpack YAML and a run-spec YAML.

| Directory | Simulation | Toolpack | Run-spec |
|-----------|------------|----------|----------|
| `examples/toy_cli/` | Branin (local) | `branin.toolpack.yaml` | `branin.run.yaml` |

## Toy Branin: `toy_cli`

A two-parameter minimization of the analytic [Branin function][branin]. Each
"simulation" runs as a local background process, so the whole workflow (setup,
submit, monitor, postprocess, cancel, resume) works on a laptop without a
scheduler. The tools live in `smaug.tools.toy.branin`. That module is a good
template for wrapping a new code: replace the local subprocess with `sbatch` and
the process check with `squeue`/`sacct`.

[branin]: https://www.sfu.ca/~ssurjano/branin.html

Toolpack (`branin.toolpack.yaml`):

```yaml
version: 1
workspace: ./async_opt_branin
sim_agent:
  workspace_subdir: .
  poll_interval: 2
  default_deck_filename: branin_deck.json
  default_output_filename: branin_output.json
tools:
  setup: smaug.tools.toy.branin:setup_branin
  submit: smaug.tools.toy.branin:submit_branin_local
  job_status: smaug.tools.toy.branin:check_branin_status
  postprocess: smaug.tools.toy.branin:branin_metric
  # Optional. When omitted, cancellation uses a built-in SLURM scancel
  # fallback (or local-only bookkeeping if scancel is unavailable).
  cancel: smaug.tools.toy.branin:cancel_branin_local
```

Run-spec (`branin.run.yaml`, without the commented-out `optimizer:` block):

```yaml
goal: min
total_evals: 20
init_batch_size: 6
max_concurrent_jobs: 4
tick_seconds: 2.0
setup_tool_name: setup_branin
postprocess_tool_name: branin_metric
run_prefix: branin_opt
deck_filename: branin_deck.json
sim_output_file: branin_output.json
space:
  x1: {type: real, low: -5.0, high: 10.0}
  x2: {type: real, low: 0.0,  high: 15.0}
setup_args:
  sleep_seconds: 2.0   # artificial runtime of each "simulation"
```

Run it:

```bash
cd examples/toy_cli
smaug submit \
  --toolpack branin.toolpack.yaml \
  --run-spec  branin.run.yaml
```

The run finishes in under a minute. The best metric should approach the known
global minimum of ~0.3979. The directory also includes a resume override
(`branin_override.resume.yaml`, see {doc}`resume`) and a backend configuration
for `smaug submit-backend` (`submit_opt_branin.yaml`).

## After a run

For all examples, monitor and export results with:

```bash
smaug status    --run-dir <workspace>/<run_id>
smaug logs      --run-dir <workspace>/<run_id> --follow
smaug export-csv --run-dir <workspace>/<run_id>
```

The `<workspace>` is the `workspace` value from the toolpack (for example
`./async_opt_branin` for the toy example).
