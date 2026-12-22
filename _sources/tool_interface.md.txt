# Tool Interface

SMAUG is simulation-code agnostic. You integrate a simulation by providing a
small set of **tools**: LangChain `@tool`-decorated Python callables that follow
a standardized argument-naming contract. Each optimization run uses exactly one
setup tool and one (optional) postprocess tool.

## The standard argument contract

| Tool | Required standard args | Returns |
|------|------------------------|---------|
| **setup** | `PATH_TO_DECK`, `DECK_FILE` (+ simulation parameters) | (writes the input deck) |
| **submit** | `PATH_TO_DECK`, `DECK_FILE` | a `job_id` string |
| **job_status** | `PATH_TO_OUTPUT`, `SIM_OUTPUT_FILE`, `job_id` | a status dict |
| **postprocess** | `PATH_TO_OUTPUT`, `SIM_OUTPUT_FILE` | `{"metric": float}` |
| **cancel** (optional) | `job_id` (MAY also declare `PATH_TO_OUTPUT` / `SIM_OUTPUT_FILE`) | (terminates a job) |

Notes:

- **Optimized parameters** reach the setup tool automatically as `params`; do not
  also declare them as fixed arguments.
- The **postprocess** tool must return a dictionary containing a numeric
  `metric` (a `result` key is also accepted). A trial only counts toward the
  evaluation budget when the job completes **and** a numeric metric is obtained.
- The **cancel** tool is optional. When omitted, `AsyncSimAgent.cancel_job`
  falls back to a built-in SLURM `scancel`, or to local-only bookkeeping if
  `scancel` is not on the `PATH`.

## Parameters: fixed vs. optimized

Every parameter name lands in **exactly one** of two places -- never both:

- **`space`** (in the run-spec) -- parameters to **optimize**. They are supplied
  to the setup tool automatically as `params`.
- **`*_args`** blocks (`setup_args`, `submit_args`, `check_status_args`,
  `post_args`) -- **fixed** values passed to the matching tool.

Optimized parameters are specifically excluded from `setup_args`.

## Minimal example

```python
from langchain_core.tools import tool


@tool
def setup_deck(PATH_TO_DECK: str, DECK_FILE: str, param1: float, param2: int) -> str:
    """Write the input deck for a simulation."""
    deck_path = f"{PATH_TO_DECK}/{DECK_FILE}"
    # ... render a template using param1, param2 ...
    return deck_path


@tool
def submit_slurm(PATH_TO_DECK: str, DECK_FILE: str) -> str:
    """Submit the job to SLURM and return its job id."""
    # ... sbatch ... parse job id ...
    return "123456"


@tool
def check_status(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str, job_id: str) -> dict:
    """Return the current status of the job."""
    # ... query the scheduler / look for the completion marker ...
    return {"status": "COMPLETED", "exit_code": 0}


@tool
def extract_metric(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str) -> dict:
    """Extract the scalar objective from the output."""
    # ... parse SIM_OUTPUT_FILE ...
    return {"metric": 42.0}
```

## The `sim_output_file` two roles

`sim_output_file` serves two purposes:

1. **Completion marker** -- the SLURM status tool typically keys the `COMPLETED`
   state on its existence under `PATH_TO_OUTPUT/<dump_path>/`.
2. **Postprocess input** -- if the postprocess tool reads a single file (for
   example, `trajectories.csv` or `output.visar`), this is that file. If the
   postprocess tool instead reads from a dump *directory*, `sim_output_file` is
   only the sentinel file.

## Validation

Tools are validated when a toolpack is loaded (see {doc}`toolpack`). The loader
checks that each tool is properly `@tool`-decorated and declares the required
standard arguments for its role.

## Tools in a separate Python environment

If your tool code needs packages that cannot be installed in the SMAUG venv, write
the same contract as plain functions in their own venv. Then use the generic
bridge tools in `smaug.tools.bridge`, which call those functions through the
`smaug_bridge` worker. See {doc}`bridge`.
