# Toolpack Configuration

A **toolpack** is a YAML file that declares your simulation tools and the
`AsyncSimAgent` defaults. It is loaded by `smaug.toolpack.load_toolpack`, which
resolves and validates each tool reference and produces a `ToolpackResolved`
object. That object's `create_async_simagent()` method instantiates a configured
`AsyncSimAgent`.

## Schema

```yaml
version: 1
workspace: ./my_workspace          # base workspace directory
sim_agent:
  workspace_subdir: "."            # always "." for optimization runs
  poll_interval: 60                # seconds between background status polls
  default_deck_filename: input.in  # default input-deck filename
  default_output_filename: sim.output  # default simulation output / marker
tools:
  setup: my_pkg.mod:setup_fn       # exactly one setup tool
  submit: my_pkg.mod:submit_fn     # exactly one submit tool
  job_status: my_pkg.mod:status_fn # exactly one job-status tool
  postprocess: my_pkg.mod:postprocess_fn  # exactly one (see note below)
  cancel: my_pkg.mod:cancel_fn     # optional
```

## Field reference

| Field | Description |
|-------|-------------|
| `version` | Toolpack schema version (currently `1`). |
| `workspace` | Base directory for the agent's run directories. |
| `sim_agent.workspace_subdir` | Subdirectory under `workspace`; use `"."`. |
| `sim_agent.poll_interval` | Background monitor poll interval, in seconds. |
| `sim_agent.default_deck_filename` | Default input-deck filename. |
| `sim_agent.default_output_filename` | Default output / completion-marker filename. |
| `tools.setup` | Dotted reference to the setup tool. |
| `tools.submit` | Dotted reference to the submit tool. |
| `tools.job_status` | Dotted reference to the job-status tool. |
| `tools.postprocess` | Reference to the postprocess tool (a single ref, **not** a list). |
| `tools.cancel` | Optional cancel tool reference. |

:::{note}
At the toolpack-loader level `postprocess` may be omitted (an `AsyncSimAgent`
can manage jobs without extracting a metric). For **optimization**, however, a
postprocess tool is effectively required: `AsyncSimOptAgent.start_run` raises a
`RuntimeError` if no postprocess tool is available, because a trial only counts
toward the evaluation budget when a numeric `metric` is obtained (see
{doc}`tool_interface`). In practice, always declare exactly one `postprocess`
tool for optimization runs.
:::

## Tool references

Tool references use the form `module.submodule:function_name`. Both `module:attr`
and `module.attr` forms are accepted (resolved by `smaug.toolpack._import_ref`).

## Loading a toolpack programmatically

```python
from smaug.toolpack import load_toolpack

tp = load_toolpack("my_tools.yaml")  # -> ToolpackResolved
agent = tp.create_async_simagent()  # -> AsyncSimAgent
```

`load_toolpack` imports each referenced tool, verifies it is `@tool`-decorated,
and checks that it declares the standard arguments required for its role (see
{doc}`tool_interface`). Any import or validation error is reported immediately so
misconfigured toolpacks fail fast.

## Deprecated: `slurm_orchestrator`

Older toolpack examples included a `slurm_orchestrator` block. **It is deprecated
and should be omitted.** Backend/sbatch submission is configured separately via a
`submit_opt.yaml` file passed to `smaug submit-backend` (see {doc}`cli`).
