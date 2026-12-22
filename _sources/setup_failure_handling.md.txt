# Setup Failure Handling

## Overview

This page describes how SMAUG handles setup and submission failures during
optimization runs.

## The problem

If a setup tool fails (for example, given invalid parameters), a naive optimizer
would catch the exception but leave no record in the job registry. That would
mean:

- no persistent record of which parameters caused failures;
- no way to debug what went wrong; and
- the risk of retrying failed parameter combinations on resume.

## How SMAUG handles it

### `AsyncSimAgent.submit_job()`

`submit_job` records failures in the job registry **before** re-raising the
exception:

1. **Early path resolution** -- the run directory and deck filename are resolved
   before setup is attempted.
2. **Synthetic `job_id`** -- failures receive a unique id such as
   `setup_failed_1234567890`.
3. **Separate handling** -- setup failures and submit failures are caught
   independently so they can be distinguished.
4. **Registry persistence** -- the failed job is added to the completed set with
   `status = JobStatus.FAILED`, an `error_message`, the offending parameters, and
   timestamp information.

### Querying failures

`AsyncSimAgent.list_setup_failures()` returns all recorded setup/submit failures
from the registry.

### In the optimizer

`AsyncSimOptAgent` treats a failed submission as a `FAILED` trial: it does not
count toward `total_evals`, and it is not re-attempted on resume.

## Benefits

- **Persistent failure records** -- every submission attempt is recorded.
- **Debugging support** -- inspect `job_registry.json` to see the failed
  parameters and error messages.
- **Resume compatibility** -- failed trials are loaded and are not retried.
- **Distinguishable failures** -- setup, submit, and runtime failures can be told
  apart.

## Example registry entry

A failed setup produces a registry entry similar to:

```json
{
  "completed_jobs": {
    "setup_failed_1234567890": {
      "job_id": "setup_failed_1234567890",
      "status": "FAILED",
      "params": {"bad_param": -999},
      "error_message": "Setup failed: Invalid parameter value",
      "setup_tool_name": "my_setup_tool",
      "run_dir": "/path/to/trial_0042",
      "end_time": 1234567890.123
    }
  }
}
```

## Querying failures programmatically

```python
failures = agent.list_setup_failures()
for failure in failures:
    print(f"Failed params: {failure.params}")
    print(f"Error: {failure.error_message}")
```
