# Software Architecture

This page describes the Python module hierarchy and key classes in SMAUG.

## Module organization

```text
src/smaug/
|-- agents/            # Core asynchronous agent implementations
|-- tools/             # Simulation tool implementations (code-specific)
|-- orchestrator/      # Production workflow runners (no LLM)
|-- reporting/         # Result export (CSV)
|-- toolpack.py        # Tool configuration loader
`-- cli.py             # Command-line interface
```

## Core modules

### `agents/`

The production asynchronous agents:

- **`async_simagent.py`**
  - `AsyncSimAgent` -- manages job submission, background monitoring, and
    post-processing. See {doc}`agents/async_simagent`.
  - `JobInfo` -- dataclass tracking a single job's state.
  - `JobStatus` -- enum for the job lifecycle (PENDING, RUNNING, COMPLETED,
    FAILED, ...), with `is_failure()` / `is_terminal()` helpers.
- **`async_simoptagent.py`**
  - `AsyncSimOptAgent` -- orchestrates Bayesian optimization campaigns. See
    {doc}`agents/async_simoptagent`.
  - `OptimizationRun` -- run configuration and trial history.
  - `TrialRecord` -- per-trial state.
  - `_SpaceCodec` / `_Dim` -- bidirectional encoding between simulator params and
    the normalized `[0, 1]^d` space (`real`, `int`, `cat`).
- **`utils.py`** -- shared helpers used for tool validation and introspection
  (e.g. `_ensure_decorated`, `_ensure_tool_has_required_args`,
  `_field_list_from_args_schema`).

:::{note}
The previously documented `agents/deprecated/` package (the LLM-powered
`SimulationAgentD` and `SimOptimizerAgentD`) has been removed. There is no
`deepagents`-based interface in the current codebase.
:::

### `tools/`

Simulation-specific tool implementations following the standardized interface
(see {doc}`tool_interface`). These are treated as pluggable integrations and are
not documented in detail here yet; see {doc}`tools`.

### `orchestrator/`

Production workflow execution without any LLM overhead:

- **`optimize_runner.py`** -- the main runner.
  - `main()` -- start a new optimization run from a toolpack + run-spec.
  - `resume_main()` -- resume an interrupted run with optional space changes.
  - `load_run_spec()` / `prepare_run_directory()` -- helpers for loading specs
    and preparing run directories, plus event logging and status persistence.
- **`sbatch_generator.py`** -- backend submission helpers.
  - `load_submit_config()` -- load a `submit_opt.yaml` backend config.
  - `generate_sbatch_script()` -- render an `sbatch` script for backend runs.

### `reporting/`

- **`csv_export.py`**
  - `export_params_metrics_csv(run_dir, out_path=None)` -- export trial
    parameters and metrics to CSV.

### `toolpack.py`

Configuration-based tool loading (see {doc}`toolpack`):

- `SimAgentDefaults` -- agent initialization defaults.
- `ToolpackResolved` -- resolved tools + configuration, with
  `create_async_simagent()`.
- `load_toolpack()` -- parse and validate a toolpack YAML.
- `_import_ref()` -- resolve `module:attr` or `module.attr` references.

### `cli.py`

The command-line interface (see {doc}`cli`). Command handlers include
`cmd_submit`, `cmd_submit_backend`, `cmd_resume`, `cmd_resume_backend`,
`cmd_status`, `cmd_logs`, `cmd_stop`, and `cmd_export_csv`, wired together by
`build_parser()` and `main()`.

## Key design patterns

### Standardized tool interface

All tools are LangChain `@tool` callables following a consistent argument-naming
contract (`PATH_TO_DECK`/`DECK_FILE` for setup/submit;
`PATH_TO_OUTPUT`/`SIM_OUTPUT_FILE` (+ `job_id`) for status/postprocess). See
{doc}`tool_interface`.

### State persistence

- **Job registry** (`job_registry.json`) -- all submitted jobs with metadata,
  split into `active_jobs` and `completed_jobs`.
- **Run directory artifacts** -- `run_spec.json`, `status.json`, `events.log`,
  and `toolpack.resolved.json` (see {doc}`resume`).

### Async-first design

- **Background monitoring** -- `AsyncSimAgent` runs a monitor task that polls the
  scheduler and triggers post-processing on completion.
- **Orchestration loop** -- `AsyncSimOptAgent` runs a background loop that
  collects completions, fits the GP surrogate, proposes candidates, and submits
  jobs to maintain concurrency.

### Workspace isolation

Each agent operates in its own workspace directory, with trial-specific
subdirectories. Paths are validated to stay within the workspace.

## Optimization data flow

1. **Toolpack loading:** `load_toolpack()` produces `ToolpackResolved`, whose
   `create_async_simagent()` builds an `AsyncSimAgent`.
2. **Run start:** `AsyncSimOptAgent.start_run()` creates an `OptimizationRun` and
   launches the orchestration loop.
3. **Job submission:** the loop asks `AsyncSimAgent.submit_job()` to run
   setup/submit tools and register a `JobInfo`.
4. **Background monitoring:** the monitor polls status and runs post-processing on
   completion, updating the registry.
5. **Completion collection:** completed jobs update `TrialRecord`s and the GP
   training data.
6. **Candidate proposal:** the GP is fit and a new candidate is proposed with
   `qLogNoisyExpectedImprovement`, then submitted.

## Entry points

### CLI

```bash
smaug submit --toolpack tools.yaml --run-spec opt.yaml
smaug resume --toolpack tools.yaml --run-dir ./run_001
smaug status --run-dir ./run_001
```

### Orchestrator (no LLM)

```bash
python -m smaug.orchestrator.optimize_runner \
    --toolpack tools.yaml \
    --run-spec opt.yaml
```

## Dependencies

- **Core:** `asyncio`, `dataclasses`, `json`, `yaml`.
- **Optimization:** `torch`, `botorch`, `gpytorch`.
- **Tools:** `langchain` / `langchain-core` (for the `@tool` decorator).
- **HPC:** SLURM (external, accessed through tools).
