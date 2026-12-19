# Plan: raise `smaug` test coverage from ~56% to at least 80%

## Goal

Raise line coverage of `src/smaug` (the number CI uploads to Coveralls) from
55.8% to **at least 80%**. The tests should exercise real behavior and edge
cases, not just execute lines. The test suite must stay fast enough for CI
(under ~30 s locally; today it takes ~8 s).

Out of scope:
- Changing `src/` behavior. If a test exposes a bug, it is recorded here and
  reported. It is not fixed without approval.
- `smaug_bridge`, which is a separate package and is not in `--cov=smaug`.

## Baseline (measured 2026-12-18, `smaug_ci` @ `76105bc`, `.venv`)

The CI command reports 3534 statements with 1562 missed, which is 55.8%. Reaching
80% means **at most 707 missed lines**, so about 855 more lines need covering.

| File | Stmts | Missed | Cover |
|---|---:|---:|---:|
| `agents/async_simoptagent.py` | 1099 | 562 | 49% |
| `orchestrator/optimize_runner.py` | 551 | 435 | 21% |
| `cli.py` | 370 | 247 | 33% |
| `agents/async_simagent.py` | 466 | 105 | 77% |
| `reporting/bo_health.py` | 491 | 81 | 84% |
| `reporting/csv_export.py` | 53 | 48 | 9% |
| `orchestrator/sbatch_generator.py` | 108 | 25 | 77% |
| `tools/toy/branin.py` | 92 | 18 | 80% |
| `toolpack.py` | 107 | 17 | 84% |
| `agents/utils.py` | 60 | 17 | 72% |
| `tools/bridge.py` | 134 | 7 | 95% |

The biggest gaps are code that only runs during a real optimization run:
- `optimize_runner.main` (186 missed) and `resume_main` (193).
- `AsyncSimOptAgent.resume_run` (158) and `_collect_tick_diagnostics` (76).
- `start_run`, `_submit_model_batch` and `_build_train_data`.
- The CLI command handlers (`cli.py`, ~250).
- `export_params_metrics_csv` (48).

No existing test drives `optimize_runner.main` end to end.

### Feasibility probe

I ran a tiny real run with the toy Branin tools in `/tmp`, with these settings:
- 5 evaluations, `init_batch_size: 3`, `max_concurrent_jobs: 2`.
- `tick_seconds: 0.1`, `poll_interval: 0.1`, `sleep_seconds: 0`.
- Reduced acquisition settings: `num_restarts: 2`, `raw_samples: 32`,
  `maxiter: 20`.
- A fixed Sobol `seed`.

It took **3.6 s as a separate process**, including ~2 s of imports, and
produced a complete run directory. Running the scenario below under coverage
and combining it with the current suite took total coverage from
**55.8% to 75.0%** (887 missed lines):

> `smaug submit` → `status` / `logs` / `export-csv` / `diagnose` →
> `resume` with a higher `total_evals` → `stop`

So the plan is: one family of fast end-to-end tests (Phase 1) for most of the
gain, then targeted edge-case tests (Phases 2-5) for the last ~180 lines and a
margin above 80%.

## Conventions for all new tests

The existing tooling enforces these:
- **Ruff:** full type annotations and Google docstrings. CI runs `ruff check`,
  `ruff check --preview` and `ruff format --check` on `tests/`.
- **Warnings are errors** (`filterwarnings = ["error", ...]`). Close every file.
  Make sure toy subprocesses are reaped, because a still-running `Popen`
  raises a `ResourceWarning`.
- Everything runs in `tmp_path`, with nothing written into the repo.
  Deterministic seeds; no network; no SLURM. `sbatch`, `squeue` and `scancel`
  are mocked with `monkeypatch` or `shutil.which` stubs, following
  `tests/test_cli_backend_commands.py`.
- Run in process (call `cli.main([...])` or `optimize_runner.main([...])`), not
  through `subprocess`, so pytest-cov sees the lines.

## Phases

The estimated gains come from the combined measurement above, plus per-function
missed-line counts. Each phase ends with the coverage command and a timing
check.

### Phase 0: shared fixtures (`tests/conftest.py`, new)

- `toy_configs(tmp_path)` writes a fast toy toolpack and run spec (settings
  above), and returns their paths plus a helper to find the run directory.
- `restore_signal_handlers` (autouse for the new modules). `main()` and
  `resume_main()` call `signal.signal` for SIGINT, SIGTERM and SIGUSR1
  (`optimize_runner.py:126-128`). The fixture saves these with
  `signal.getsignal` and restores them, so pytest keeps working Ctrl-C.
- A `completed_run` fixture (module scope) runs the toy optimization once.
  Read-only tests then share its run directory, so the slow part runs once
  per module.
- A small fake-`sbatch` helper that records argv and returns
  `"Submitted batch job 123"`, built from the existing pattern.

### Phase 1: end-to-end toy CLI tests (`tests/test_e2e_toy_cli.py`). Estimate: 56% to ~75%

1. `smaug submit` runs to `done: true`. Check that `status.json`,
   `job_registry.json`, `run_spec.json`, `bo_diagnostics.json` and
   `events.log` exist and agree. Check that the number of successful trials
   equals `total_evals`.
2. Read-only commands against the shared run:
   - `status` and `logs` print the expected content.
   - `export-csv` writes the expected columns and rows (default path and
     `--out`).
   - `diagnose` produces text, `--json` that parses, and a file with `--out`.
3. `smaug resume` with an override spec that raises `total_evals`. It
   continues the trial count, keeps the earlier trials, and increments
   `resume_generation` in `bo_diagnostics.json`.
4. `smaug stop` writes `stop.flag` with the requested `cancel_jobs`
   directive.

Main targets: the happy paths of `optimize_runner.main` and `resume_main`,
`AsyncSimOptAgent.start_run`, `resume_run`, `_orchestrate_run`,
`_submit_model_batch`, `_build_train_data`, `_collect_tick_diagnostics`,
`csv_export`, and the `cli` handlers for status, logs, stop, export-csv and
diagnose.

### Phase 2: runner edge paths (`tests/test_optimize_runner_paths.py`). Estimate: +~120 lines

- **Input validation returns code 2** (parametrized), in `main` at
  `optimize_runner.py:469-623` and the matching block in `resume_main`:
  - unreadable or invalid toolpack;
  - missing run spec;
  - missing `setup_tool_name`;
  - `space` that is not a mapping;
  - invalid `optimizer:` or `diagnostics:` blocks;
  - the `max_total_jobs` warning path.
- **Backend mode with a pre-created `--run-dir`.** This allows pre-seeding a
  `stop.flag`, which tests these paths in the run loop
  (`optimize_runner.py:699-766`, `1040-1107`) deterministically:
  - stop with `cancel_jobs: true`, which cancels through the toy cancel tool;
  - stop with `cancel_jobs: false`;
  - a malformed `stop.flag` (the `error_reading_stop_flag` event);
  - the legacy empty `stop.flag` (the default reason "user").
- `_warn_on_toolpack_mismatch` on resume with a changed toolpack.
- `_write_json_atomic` failure cleanup, by monkeypatching `os.replace` to
  raise.
- Exception handling at the end of `main` and `resume_main` (`780-797`,
  `1121-1138`), including an exception raised from the orchestrator.

### Phase 3: CLI backend commands (`tests/test_cli_backend_paths.py`). Estimate: +~70 lines

`cmd_submit_backend` (30 missed) and `cmd_resume_backend` (53 missed) are
mostly error branches (`cli.py:75-390`):
- missing or invalid toolpack, run spec or submit config;
- `sbatch` not found;
- `sbatch` returning non-zero;
- `sbatch` output that can't be parsed;
- a run directory that doesn't exist or isn't a run;
- the disallowed-space-change and allowed-space-change flags.

Everything uses the fake `sbatch`, and no jobs are submitted. Also covered:
`build_parser` and help paths, plus `cmd_logs --follow`, stopped by
monkeypatching `time.sleep` to raise after a few iterations.

### Phase 4: resume and space-change logic (`tests/test_resume_space_change.py`). Estimate: +~90 lines

Unit tests at the agent level, with no run loop:
- **`merge_run_specs`** (28 missed): nested deep-merge of `optimizer:` and
  `diagnostics:`, rejected keys, and how `space` overrides interact.
- **`_SpaceCodec.encode_one_with_policy`**, `encode_one` and `decode_one`
  (63 missed):
  - additions, with and without `allow_additions`, and
    `default_new_param_normalized`;
  - removals, with and without `allow_removals`;
  - int, real and categorical round-trips, including out-of-range and
    rounding cases.
- **`resume_run` validation branches** (`async_simoptagent.py:1826-1986`):
  incompatible space without a policy, a missing run state, and a budget
  that is already met.
- **`_resubmit_cancelled_trial`** (20 missed) and `_collect_completions`
  failure handling.

### Phase 5: margin, smaller modules. Estimate: +~80 lines

- **`async_simagent`:**
  - `wait_for_jobs` and `submit_batch_jobs`;
  - `_load_job_registry` and `_parse_jobs` with corrupt or legacy registry
    JSON;
  - the `check_job_status` and `postprocess_job` error branches;
  - `stop_job_monitor`.
- **`sbatch_generator`:** `load_submit_config` errors and the optional
  branches of `generate_sbatch_script`.
- **`csv_export`:** an empty run, missing metrics, and unions of mixed
  parameter keys.
- **`bo_health`:** the branches of `render_report_text` and `_fmt`.
- **`toolpack` and `agents/utils`:** malformed `module:function` references
  and schema-type mapping.

### Phase 6: dropped

You will set up the coverage gate yourself in GitHub and Coveralls. No repo
change is needed.

## Expected outcome

| After | Estimated line coverage |
|---|---|
| Phase 1 | ~75% (probe scenario). **Measured: 75.8% (856 missed), +15 tests, +~3 s** |
| Phase 2 | ~78% |
| Phase 3 | ~80% |
| Phase 4 | ~83% |
| Phase 5 | ~85% |

These are estimates. After each phase I will measure the actual number and
update this table. If a phase falls short, the next one gets more tests in
the files that are still weakest.

## Verification (each phase)

1. Run the CI command:
   `pytest -v --cov-config=pyproject.toml --cov-report=lcov:./coverage/lcov.info --cov=smaug`.
   Also add `--cov-report=term-missing` locally to see the uncovered lines.
2. Run `ruff check`, `ruff check --preview` and `ruff format --check`. All
   must pass.
3. Run `pytest --durations=10`. The new tests should add less than ~20 s in
   total.
4. Run the suite twice, to catch nondeterminism such as Sobol, timing or
   leftover subprocesses.

## Risks

- **Timing flakiness** in the end-to-end tests, from polling at intervals of
  0.1 s. Assert on final state only, never on intermediate timing. Bound
  every loop with the run budget, not with wall-clock time.
- **Child processes:** a toy simulation subprocess can outlive its test. The
  fixtures wait for or terminate anything left in `branin._PROCESSES`.
- **Process-global state:** signal handlers, logging configuration, and the
  toy module's `_PROCESSES` dict. All are reset by fixtures.
- **Bugs found:** if tests uncover real bugs, I'll mark the test `xfail` with
  the bug noted, list it in the summary, and not fix it without approval.

## Decisions (resolved 2026-12-18)

1. **CI gate:** you will configure it in GitHub and Coveralls. There is no
   `fail_under` in the repo.
2. **Metric:** line coverage only. There is no `--cov-branch`.
3. **Toy subprocess:** `branin._run_simulation` stays uncovered.

## Results (2026-12-18)

The full suite ran 6 times in a row with the CI command. Every run gave
**95.0% line coverage** (189 of 3534 lines missed), with 462 passed, 1
skipped and 2 xfailed, in about 17 s. Ruff is clean.

| Module | Before | After |
|---|---:|---:|
| `agents/async_simoptagent.py` | 49% | 93% |
| `orchestrator/optimize_runner.py` | 21% | 95% |
| `cli.py` | 33% | 93% |
| `agents/async_simagent.py` | 77% | 97% |
| `reporting/bo_health.py` | 84% | 97% |
| `reporting/csv_export.py` | 9% | 96% |
| `orchestrator/sbatch_generator.py`, `toolpack.py`, `agents/utils.py` | 72-84% | 100% |

**New test files:** `conftest.py`, `test_e2e_toy_cli.py`,
`test_optimize_runner_paths.py`, `test_cli_backend_paths.py`,
`test_resume_space_change.py`, `test_async_simagent_paths.py` and
`test_reporting_toolpack_paths.py`. Phases 2-5 were drafted by sub-agents and
reviewed and verified by me.

### Test-harness fixes made along the way

- **`GP_JITTER_FILTER`** (in `conftest.py`) is applied to modules that run
  full toy optimizations. Small GP fits sometimes emit GPyTorch's "A not p.d.,
  added jitter" `NumericalWarning`, and `filterwarnings = error` made those
  tests flaky.
- **`contain_background_activity`** is an autouse fixture in `conftest.py`. It
  joins leftover agent threads and detaches the per-agent `StreamHandler`s
  bound to closed pytest capture streams. Without it, runs printed "I/O
  operation on closed file". It runs before the toy subprocesses are reaped;
  otherwise a straggler thread can launch a child process after the reap.

## Bugs and src observations found (not fixed; need approval)

1. **`wait_for_jobs` never finishes for specific failure states.**
   `async_simagent.py:1220-1224` hard-codes `COMPLETED`, `FAILED` and
   `CANCELLED` as terminal, but the agent also records specific failures
   (`SIMULATION_FAIL`, `METRIC_FAIL` and so on, which are in
   `TERMINAL_STATUSES`). `postprocess_job` (`:946-950`) calls it with no
   timeout, so post-processing a failed job waits forever.
   - Fix: `job_info.status.is_terminal()`.
   - Test: `test_wait_for_jobs_returns_promptly_for_simulation_failure`
     (strict xfail).
2. **The shipped example submit config fails to load.**
   `examples/toy_cli/submit_opt_branin.yaml:23` has `module_loads:` followed
   only by comments, which YAML reads as `null`, and `load_submit_config`
   (`sbatch_generator.py:84-85`) rejects it as not a list.
   - Fix: `module_loads: []` in the example, or treat `null` as `[]` in the
     loader.
   - Test: `test_submit_config_yaml_roundtrip_matches_example` (strict xfail).
3. **A missing `setup_tool_name` is not detected.** `str(rs.get(...))` turns a
   missing key into the truthy string `"None"`, so the "missing" checks in
   `optimize_runner.main` and `cli.cmd_submit_backend` never trigger.
4. **The stop flag is parsed twice with different rules.** A YAML-format
   `stop.flag` cancels jobs, then still logs `error_reading_stop_flag`,
   because the second read is JSON-only.
5. **Stop details are lost from `status.json`.** It is rewritten after a stop,
   which drops the `stopped` and `cancelled_jobs` keys.
6. **Log handlers accumulate.** Every `AsyncSimAgent` and `AsyncSimOptAgent`
   adds a new `StreamHandler` to a shared logger and never removes it
   (`async_simagent.py:318-323`), so handlers pile up in long-lived processes.
