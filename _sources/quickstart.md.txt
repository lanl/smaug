# Quick Start

This walkthrough shows the fastest path to running an optimization campaign with
the `smaug` CLI. It assumes you already have four LangChain `@tool`-decorated
callables for your simulation (see {doc}`tool_interface`).

## 1. Define your tools in a toolpack

Create a toolpack YAML that declares your simulation tools and the
`AsyncSimAgent` defaults:

```yaml
version: 1
workspace: ./my_optimization
sim_agent:
  workspace_subdir: "."
  poll_interval: 60
  default_deck_filename: input.in
  default_output_filename: sim.output
tools:
  setup: my_tools.simulation:setup_deck
  submit: my_tools.simulation:submit_slurm
  job_status: my_tools.simulation:check_status
  postprocess: my_tools.simulation:extract_metric
```

See {doc}`toolpack` for the full schema.

## 2. Describe the optimization in a run-spec

```yaml
setup_tool_name: setup_deck
postprocess_tool_name: extract_metric
goal: max
total_evals: 50
init_batch_size: 10
max_concurrent_jobs: 20
tick_seconds: 30
deck_filename: input.in
sim_output_file: sim.output
space:
  param1: {type: real, low: 0.1, high: 10.0}
  param2: {type: int,  low: 1,   high: 100}
```

:::{note}
`init_batch_size` must satisfy the GP constraint `init_batch_size >= max(3, d + 1)`,
where `d` is the number of parameters in `space`.
:::

## 3. Submit the run (foreground)

```bash
smaug submit --toolpack my_tools.yaml --run-spec optimization.yaml
```

On startup you will see a line like:

```text
Started run_id: opt-YYYYMMDD-HHMMSS-XXXX
```

The run directory is created under the toolpack workspace.

## 4. Monitor progress

```bash
smaug status --run-dir <workspace>/<run_id>
smaug logs   --run-dir <workspace>/<run_id> --follow
```

## 5. Stop or export results

```bash
# Ask the runner to stop on its next tick, cancelling outstanding sim jobs
smaug stop --run-dir <workspace>/<run_id> --cancel-sim-jobs

# Export completed-trial parameters and metrics to CSV
smaug export-csv --run-dir <workspace>/<run_id>
```

## Programmatic alternative

You can also drive optimization directly from Python:

```python
from smaug.toolpack import load_toolpack
from smaug.agents.async_simoptagent import AsyncSimOptAgent

tp = load_toolpack("my_tools.yaml")
sim_agent = tp.create_async_simagent()

opt = AsyncSimOptAgent(workspace="./optimization", sim_agent=sim_agent)

run = opt.start_run(
    setup_tool_name="setup_deck",
    space_json='{"param1": {"type": "real", "low": 0.1, "high": 10.0}}',
    goal="max",
    total_evals=50,
    init_batch_size=10,
    max_concurrent_jobs=20,
    # ... other parameters
)
```

For the full method signatures see {doc}`agents/async_simoptagent`.
