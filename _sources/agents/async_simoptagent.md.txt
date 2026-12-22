# AsyncSimOptAgent

`AsyncSimOptAgent` is an **asynchronous batch Bayesian optimizer** for expensive
simulations. It keeps a fixed pool of scheduler jobs running via an
`AsyncSimAgent` subagent, while continuously learning a surrogate model
(BoTorch / GPyTorch) from completed results and proposing new candidates.

:::{note}
Earlier versions of SMAUG drove this agent through an LLM (`deepagents`) with a
prompt-facing tool called `start_async_optimization`. That interface has been
removed. Optimization runs are now started programmatically via `start_run(...)`
or through the {doc}`../cli`.
:::

## What problem it solves

When simulation evaluations are slow and executed on a scheduler, *synchronous*
Bayesian optimization wastes resources by waiting for a whole batch to finish
before proposing new points. `AsyncSimOptAgent` instead:

1. submits an initial exploration batch (Sobol);
2. watches for completions;
3. updates the surrogate model as each result arrives; and
4. immediately submits replacements to maintain a target concurrency.

It also accounts for **pending evaluations** in the acquisition function to
reduce redundant proposals.

## Key concepts

**Subagent (`AsyncSimAgent`).** `AsyncSimOptAgent` does not know how to run your
simulator; it delegates all execution to an owned `AsyncSimAgent`. A run is
routed to the correct subagent via its `setup_tool_name`.

**Runs and trials.**

- A **run** (`OptimizationRun`) is a full optimization session: one parameter
  space, one objective, one set of limits.
- A **trial** (`TrialRecord`) is a single parameter suggestion and its
  corresponding scheduler job.

The optimizer maintains an append-only `trials` list, an `in_flight` map of
`job_id -> trial_id`, and `best_metric` / `best_params`.

**Parameter-space codec.** Optimization happens in a normalized unit cube
`[0, 1]^d`. `_SpaceCodec` encodes/decodes between user parameter dicts and
normalized vectors and supports `real`, `int`, and `cat` dimensions.
Categoricals are encoded as indices mapped into `[0, 1]` and decoded by rounding.

**Bayesian optimization core.** Once enough completed points exist, the agent
fits a BoTorch `SingleTaskGP` and proposes candidates with the
`qLogNoisyExpectedImprovement` acquisition function, calling
`set_X_pending(...)` with in-flight points so pending evaluations are accounted
for.

## Runtime dependencies

Importing `async_simoptagent` requires `torch`, `botorch`, and `gpytorch`.

## Starting a run

```python
from smaug.toolpack import load_toolpack
from smaug.agents.async_simoptagent import AsyncSimOptAgent

sim_agent = load_toolpack("my_tools.yaml").create_async_simagent()
opt = AsyncSimOptAgent(workspace="./workdir_async_opt", sim_agent=sim_agent)

space_json = """
{
  "temperature": {"type": "real", "low": 300.0, "high": 1200.0},
  "mesh_level":  {"type": "int",  "low": 1, "high": 6}
}
"""

run = opt.start_run(
    setup_tool_name="my_setup",
    space_json=space_json,
    goal="max",  # "max" or "min" (min is negated internally)
    total_evals=40,  # number of SUCCESSFUL evaluations to collect
    init_batch_size=8,  # initial Sobol batch (>= max(3, d + 1))
    max_concurrent_jobs=8,  # target in-flight concurrency
    run_prefix="async_opt",
    deck_filename="input.in",
    sim_output_file="sim.output",
    postprocess_tool_name=None,  # default chosen if omitted
    tick_seconds=15.0,
)
```

`start_run` launches the orchestration loop. If it is called from within a
running event loop the loop is scheduled as a task; otherwise a background thread
is started with `asyncio.run(...)`.

## Public API

- `start_run(...)` -- create an `OptimizationRun` and launch orchestration.
- `resume_run(...)` -- resume a saved run, optionally with space changes (see
  {doc}`../resume`).
- `merge_run_specs(...)` -- merge a saved run-spec with an override spec.
- `status_dict(run)` -- a serializable status snapshot (completed / in-flight
  counts, best metric and params, done / error).
- `run` -- property returning the current `OptimizationRun` (or `None`).
- `run_task` -- the orchestration `asyncio.Task` (or `None`).
- `cancel_all_jobs(...)` -- cancel outstanding jobs for the run.

Helpers on the run/codec include `completed_count()`, `in_flight_count()`, and
the `_SpaceCodec` methods `from_space_json`, `encode_one`, `decode_one`, and
`bounds01`.

See {doc}`../api` for full signatures.

## How orchestration works

The background loop:

1. submits the initial Sobol batch;
2. every `tick_seconds`, collects completions from the subagent;
3. computes available slots up to `max_concurrent_jobs`; and
4. submits replacements -- Sobol while there are too few completed points, then
   GP + acquisition proposals afterwards.

The run ends only when `completed_count() >= total_evals` **and**
`in_flight_count() == 0`.

## Metric-extraction contract

A trial is **successful** only when the scheduler job is `COMPLETED` **and** a
numeric metric can be obtained. Metric retrieval order:

1. use `job_info.metric_value` if the subagent provided it; otherwise
2. call the owning agent's `postprocess_job(job_id)` and parse
   `{"metric": <number>}` or `{"result": <number>}`.

If no metric can be obtained, the trial is marked `FAILED` and does **not** count
toward `total_evals`.

## Where to extend

- **New simulators / workflows:** extend `AsyncSimAgent` (add setup / postprocess
  tools), not `AsyncSimOptAgent`.
- **Parameter encoding:** edit `_SpaceCodec` (`from_space_json`, `encode_one`,
  `decode_one`).
- **Launch policy:** edit the orchestration loop (stopping condition, slot
  computation, "not enough data" heuristics).
- **Surrogate / acquisition:** edit the model-fitting and proposal helpers to
  swap the GP or acquisition function, add constraints, or tune restarts/samples.

## Troubleshooting

- **Jobs complete but trials are marked FAILED:** the postprocess tool is not
  returning a parseable numeric metric.
- **Nothing runs:** verify `setup_tool_name` exists in the subagent registry and
  the subagent is configured for your environment.
- **Duplicate / too-similar suggestions:** consider improving pending handling or
  adding explicit duplicate avoidance in the proposal step.
- **Import errors:** ensure `torch`, `botorch`, and `gpytorch` are installed.
