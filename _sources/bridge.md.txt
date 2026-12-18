# Running Tools in a Separate Python Environment

Simulation setup and post-processing code often depends on packages that cannot
(or should not) be installed in the SMAUG venv. These include site simulation
frameworks, pinned legacy stacks, and libraries that need a different Python
version. The **bridge** lets SMAUG call that code where it already lives: in a
*secondary* Python venv.

The bridge has three parts:

- **`smaug_bridge/`**: a tiny, stdlib-only worker package that you install
  **into the secondary venv**.
- **`smaug.tools.bridge`**: four generic SMAUG tools (`setup_bridge`,
  `submit_bridge`, `check_status_bridge`, `post_bridge`) that you reference from
  your toolpack.
- **`deploy_bridge.py`**: a script at the repository root that installs the
  worker and checks that SMAUG can reach your functions.

## How it works

```text
SMAUG venv                                 secondary venv (writable)
──────────                                 ─────────────────────────
smaug                                      smaug_bridge     <- deploy_bridge.py install
  smaug.tools.bridge:setup_bridge  ─JSON─▶   python -m smaug_bridge
  (configured by setup_args:                 └─ import my_sim_tools.setup
   bridge_python, bridge_target, ...)             make_deck(**kwargs)
                                           my_sim_tools     <- your package
                                           simulation dependencies
```

On every tool call, the bridge tool:

1. Launches `<bridge_python> -m smaug_bridge`, after an optional shell
   `bridge_preamble` such as `module load mysim`.
2. Sends one JSON request on stdin, naming the target function and its keyword
   arguments.
3. Reads one JSON response and checks it against the SMAUG tool contract.

Anything your function prints goes to stderr, so it cannot corrupt the response.
`SLURM_*`/`SRUN_*` variables from the orchestrator's own allocation are removed
from the worker's environment. That way the jobs your submit function launches
get a clean allocation.

## Assumptions

- The secondary environment is a **writable Python >= 3.11 venv**.
- Your tool functions are **importable in that venv**. Normally you get this by
  installing your own package into it with `pip install -e`. Your package does
  **not** live inside `smaug_bridge/`. It can be anywhere, for example in its own
  repository.
- `deploy_bridge.py` is run from a SMAUG source checkout, with the **SMAUG
  venv's** Python.

## Step 1: Write your tool functions

Write plain Python functions. Do not use the LangChain `@tool` decorator, and do
not import SMAUG or smaug_bridge. They receive keyword arguments and must return
JSON-serializable values.

| Role | Receives | Must return |
|------|----------|-------------|
| setup | `PATH_TO_DECK`, `DECK_FILE`, optimized parameters, other `setup_args` | path to the deck it wrote (`str`) |
| submit | `PATH_TO_DECK`, `DECK_FILE`, other `submit_args` | job id (`str`; an `int` is converted) |
| job status | `PATH_TO_OUTPUT`, `SIM_OUTPUT_FILE`, `job_id`, other `check_status_args` | `{"status": ..., "exit_code": ...}` |
| postprocess | `PATH_TO_OUTPUT`, `SIM_OUTPUT_FILE`, other `post_args` | `{"metric": float}` |

These are the same contracts as for ordinary tools (see {doc}`tool_interface`).
Accept `**kwargs` so that keys you do not use do not cause errors.

```python
# my_sim_tools/setup.py  (installed in the secondary venv)
import os

from mysim import write_input  # the dependency SMAUG could not install


def make_deck(*, PATH_TO_DECK: str, DECK_FILE: str, **kwargs: object) -> str:
    """Write the input deck and return its path."""
    path = os.path.join(PATH_TO_DECK, DECK_FILE)
    write_input(path, **kwargs)  # kwargs holds the optimized parameters
    return path
```

Install the package into the secondary venv:

```bash
/path/to/sim_venv/bin/python -m pip install -e /path/to/my_sim_tools
```

## Step 2: Install the bridge

From the SMAUG checkout, with the SMAUG venv's Python:

```bash
.venv/bin/python deploy_bridge.py install \
    --python /path/to/sim_venv/bin/python \
    --preamble "module load mysim"          # optional
```

The script first checks that the interpreter is Python >= 3.11, lives inside a
venv, and has pip. It then runs `pip install` of `smaug_bridge/` into that venv
and pings the installed worker through SMAUG's launcher. At the end it prints a
run-spec snippet you can paste in. Useful options:

- `--dry-run`: print the commands without running them.
- `--editable`: install with `pip install -e` (for bridge development).
- `--pip-arg=ARG`: pass an extra argument to `pip install`. Repeat it for more
  arguments, and use the `=` form for flags. On clusters without PyPI access,
  `--pip-arg=--no-build-isolation` installs using the venv's own setuptools.

Re-run `install` after updating SMAUG. The protocol version must match between
SMAUG and the installed worker.

## Step 3: Configure the toolpack and run-spec

The toolpack points at the generic bridge tools:

```yaml
tools:
  setup: smaug.tools.bridge:setup_bridge
  submit: smaug.tools.bridge:submit_bridge
  job_status: smaug.tools.bridge:check_status_bridge
  postprocess: smaug.tools.bridge:post_bridge
```

Each tool's `*_args` block in the run-spec says which function to call and
where:

```yaml
setup_tool_name: setup_bridge
postprocess_tool_name: post_bridge

setup_args:
  bridge_python: /path/to/sim_venv/bin/python
  bridge_preamble: "module load mysim"
  bridge_target: my_sim_tools.setup:make_deck
submit_args:
  bridge_python: /path/to/sim_venv/bin/python
  bridge_preamble: "module load mysim"
  bridge_target: my_sim_tools.submit:sbatch_deck
  job_script: run_job.sh              # ordinary kwarg, forwarded to the target
check_status_args:
  bridge_python: /path/to/sim_venv/bin/python
  bridge_target: my_sim_tools.status:slurm_status
post_args:
  bridge_python: /path/to/sim_venv/bin/python
  bridge_target: my_sim_tools.post:max_velocity
```

### Control keys

| Key | Required | Meaning |
|-----|----------|---------|
| `bridge_python` | yes | Absolute path to the secondary venv's `python` (`~` is expanded). |
| `bridge_target` | yes | Function to call, `pkg.mod:fn` (or `pkg.mod.fn`). |
| `bridge_preamble` | no | Shell snippet run first under `bash -lc`, e.g. `module load mysim`. Its output goes to stderr. |
| `bridge_timeout_s` | no | Kill the worker after this many seconds. The default is no timeout. |

The bridge tools remove the control keys. Every other key in the block is passed
to your function as a keyword argument. Different tools can use different
interpreters or preambles.

## Step 4: Check that SMAUG can see your tools

```bash
.venv/bin/python deploy_bridge.py check --run-spec my.run.yaml
```

For each `*_args` block that sets `bridge_target`, this launches the worker with
that block's `bridge_python` and `bridge_preamble`, exactly as a run will. It
then reports whether the target imports and is callable:

```text
Bridge: /path/to/sim_venv/bin/python (smaug_bridge 0.1.0, protocol 1, Python 3.11.9)
  OK    setup_args         my_sim_tools.setup:make_deck
  OK    submit_args        my_sim_tools.submit:sbatch_deck
  OK    check_status_args  my_sim_tools.status:slurm_status
  FAIL  post_args          my_sim_tools.post:max_velocity
        AttributeError: module 'my_sim_tools.post' has no attribute 'max_velocity'

Some targets failed.
```

The exit code is non-zero if any target fails. You can also check targets
directly:

```bash
.venv/bin/python deploy_bridge.py check --python /path/to/sim_venv/bin/python \
    --preamble "module load mysim" my_sim_tools.setup:make_deck
```

`check` only imports the functions; it does not call them. To test a function's
behavior, call it from a Python session in the secondary venv.

## Debugging inside the secondary venv

The worker has its own commands, which bypass SMAUG entirely:

```bash
/path/to/sim_venv/bin/python -m smaug_bridge ping
/path/to/sim_venv/bin/python -m smaug_bridge check my_sim_tools.setup:make_deck
```

When a bridge call fails during a run, the `BridgeError` message includes:

- the target
- the exception type and message from the secondary venv
- the remote traceback
- the end of the worker's stderr, which holds anything your function printed

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `smaug_bridge is not installed in this interpreter` | Run `deploy_bridge.py install --python <that python>`. Check that `bridge_python` points at the venv you installed into. |
| `Protocol version mismatch` | SMAUG was updated but the worker was not. Re-run `deploy_bridge.py install`. |
| `ModuleNotFoundError` for your package | Install your package into the secondary venv (`pip install -e`). If it only imports after `module load ...`, set `bridge_preamble`. |
| `pip install` fails with no network | Use `--pip-arg=--no-build-isolation` (needs setuptools in the venv). |
| `not inside a venv` | Create a venv for your tools (`python -m venv`) and install your package and the bridge into it. |
| `non-JSON-serializable value` | Return plain `str`/`int`/`float`/`bool`/`None`/`list`/`dict` values. Convert numpy scalars with `float(...)`. |
| A call hangs | Set `bridge_timeout_s` for that tool. |

## Limitations

- **One process per call.** Each tool call starts a new interpreter, which adds
  import time on every call. This is negligible next to simulation runtimes, but
  keep heavy imports out of module scope if status polling is frequent.
- **No bridged cancel tool.** The run-spec has no `cancel_args` block, so there
  is nowhere to configure one. Cancellation falls back to SMAUG's built-in SLURM
  `scancel` (see {doc}`tool_interface`).
- **JSON only.** Arguments and return values must be JSON-serializable.
