# AsyncSimAgent

`AsyncSimAgent` is a non-blocking orchestration layer for long-running HPC
simulations managed by SLURM. It submits jobs, monitors their progress in a
background asyncio task, and post-processes results as they complete -- all
through a programmatic Python API, without blocking the caller.

:::{note}
Earlier, experimental versions of SMAUG exposed an LLM / prompt-driven interface
for this agent (via the `deepagents` package, with tools such as
`agent_submit_job` and `agent_start_monitor`). That interface has been removed.
`AsyncSimAgent` is now driven entirely through the async methods documented
below.
:::

## Why asynchronous?

HPC simulations can run for minutes to days. A synchronous agent that blocks
while waiting for each job would be impractical. `AsyncSimAgent` instead:

- **submits jobs without blocking** and returns immediately;
- runs a **background monitor** (`asyncio` task) that periodically polls the
  scheduler and triggers post-processing when a job completes;
- maintains a **persistent registry** (`job_registry.json`) so job state
  survives restarts and can be resumed;
- **isolates all I/O to a workspace directory** so runs are reproducible and
  contained.

## Construction

```python
from smaug.agents.async_simagent import AsyncSimAgent

agent = AsyncSimAgent(
    workspace="./workdir_async_sim",
    setup_tool=my_setup_tool,
    submit_tool=my_submit_tool,
    job_status_tool=my_status_tool,
    postprocess_tool=my_postprocess_tool,  # optional
    poll_interval=10,
)
```

In practice you usually build the agent from a toolpack instead of passing tools
directly:

```python
from smaug.toolpack import load_toolpack

agent = load_toolpack("my_tools.yaml").create_async_simagent()
```

The tools must follow the standard argument contract described in
{doc}`../tool_interface`.

## Key concepts

**Workspace isolation.** All run directories and files live within the
configured `workspace`. Tools receive absolute paths derived from the workspace,
which prevents accidental writes elsewhere.

**Background monitor.** Started with `start_job_monitor()`; it runs an internal
coroutine that periodically calls `check_job_status()` and, on completion,
`postprocess_job()`, moving jobs from the active set to the completed set and
persisting the registry.

**Persistence and recovery.** A JSON registry
(`<workspace>/job_registry.json`) records active and completed jobs. The agent
loads it on startup and updates it on every state change. Use
`reload_registry(path)` to attach to an existing registry.

## Public API

State inspection (synchronous):

- `get_tool_registry()` -- the resolved tool registry for this agent.
- `get_job_info(job_id)` -- the `JobInfo` snapshot for a job (no scheduler call).
- `list_active_jobs()` / `list_completed_jobs()` -- job-id lists.
- `list_setup_failures()` -- failed setup/submit attempts (see
  {doc}`../setup_failure_handling`).
- `reload_registry(path)` -- load a registry from disk.

Job lifecycle (async):

- `setup_job(...)` -- prepare a run directory and write the input deck.
- `submit_job(...)` -- set up and submit a job; returns a `job_id`. Setup/submit
  failures are recorded in the registry before the exception is re-raised.
- `check_job_status(job_id)` -- query the scheduler for a job's state.
- `postprocess_job(job_id)` -- run the postprocess tool for a completed job.
- `submit_batch_jobs(...)` -- submit several jobs with a concurrency limit.
- `wait_for_jobs(...)` -- await completion of a set of jobs.
- `start_job_monitor()` / `stop_job_monitor()` -- control the background monitor.
- `cancel_job(job_id)` -- cancel a job (uses the cancel tool if provided, else a
  built-in SLURM `scancel` fallback, else local bookkeeping).
- `cleanup()` -- stop the monitor and release resources.

See {doc}`../api` for full signatures and docstrings.

## Data model

- `JobInfo` -- dataclass tracking a single job's state (parameters, paths,
  status, timestamps, metric, error message).
- `JobStatus` -- enum for the job lifecycle (e.g. `PENDING`, `RUNNING`,
  `COMPLETED`, `FAILED`), with `is_failure()` and `is_terminal()` helpers.

## Minimal programmatic example

```python
import asyncio
from smaug.toolpack import load_toolpack


async def main() -> None:
    agent = load_toolpack("my_tools.yaml").create_async_simagent()

    job_id = await agent.submit_job(
        setup_tool_name="setup_deck",
        params={"param1": 1.0, "param2": 5},
        run_dir="trial_0000",
    )

    await agent.start_job_monitor()

    # ... let the monitor poll; check status when convenient ...
    while agent.get_job_info(job_id).status.is_terminal() is False:
        await asyncio.sleep(agent.poll_interval)

    print(agent.get_job_info(job_id))
    await agent.cleanup()


asyncio.run(main())
```

## Best practices

- Keep tools small, idempotent, and quick to return.
- Use absolute paths within the workspace; the agent enforces containment.
- Choose a reasonable `poll_interval` (e.g. 5-60 s) based on job duration and
  cluster load.
- For large sweeps, use `submit_batch_jobs(...)` to enforce a concurrency limit,
  or rely on `AsyncSimOptAgent` to manage concurrency for you.
