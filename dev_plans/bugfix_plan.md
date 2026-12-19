# Plan: fix the bugs found while raising test coverage

## Goal

Fix the defects that the coverage work (see `coverage_80_plan.md`) turned up in
`smaug_public`. For each one this file records the symptom, the root cause,
the chosen fix and the test changes. Fixes land in `smaug_public` only and
reach the internal `smaug` repo (`yellow/main`) through the normal merge.

All line numbers refer to `smaug_ci` at `9ff8164`, plus the uncommitted CI
timing-test fix.

Fixes are listed in priority order. Each can be a separate commit.

---

## Bug 1: post-processing a failed job hangs forever

**Symptom.** `AsyncSimAgent.wait_for_jobs` never returns for a job that ended
in a specific failure status (`SIMULATION_FAIL`, `METRIC_FAIL`, `SETUP_FAIL` or
`SUBMIT_FAIL`). The only way out is its `timeout`. `postprocess_job` calls it
with no timeout (`async_simagent.py:946-950`), so post-processing a failed job
blocks forever instead of raising its `ValueError("... did not complete
successfully: ...")`.

**Root cause.** `wait_for_jobs` checks a hard-coded list instead of the shared
helper (`async_simagent.py:1219-1225`):

```python
if job_info.status not in [JobStatus.COMPLETED, JobStatus.FAILED,
                           JobStatus.CANCELLED]:
```

The history, from the internal repo, all on 2026-08-06 (-0600):

| Time | Commit | Change |
|---|---|---|
| 15:09 | `8f4cab3` | Added `FAILURE_STATUSES`, `TERMINAL_STATUSES` and `is_terminal()`, and replaced four terminal-state lists. `wait_for_jobs` was missed. That was harmless at the time, because the status tool's `FAILED` was still stored as `FAILED`. |
| 15:11 | `176d405` | Added `SETUP_FAIL` and `SUBMIT_FAIL`. |
| 15:13 | `fb67714` | Mapped the status tool's `FAILED` to `SIMULATION_FAIL` (`async_simagent.py:902-905`). From then on, a live run never stores a plain `FAILED`, so the `FAILED` entry in `wait_for_jobs` can never match. |

`fb67714` itself is correct. The specific cause is used downstream:
- `_collect_completions` copies it into trial records
  (`async_simoptagent.py:2836-2840`);
- `bo_health` diagnostic F reads it (`bo_health.py:739-745`).

So the fix updates `wait_for_jobs`. It does not revert `fb67714`.

**Fix.**

```python
# async_simagent.py, wait_for_jobs
if not job_info.status.is_terminal():
    all_complete = False
```

### Knock-on analysis: no regressions expected

- **In-repo callers never reach the changed branch.** Both callers of
  `postprocess_job` invoke it only after they see `COMPLETED`:
  - the job monitor (`async_simagent.py:1080-1083`);
  - `AsyncSimOptAgent._collect_completions` (`async_simoptagent.py:2765`).

  So foreground, backend and resume runs behave the same.
- **Failure statuses are already final everywhere else.** These all use
  `is_terminal()`, and no code moves a job out of a failure status:
  - `check_job_status` (`:875`, which never re-queries a terminal job);
  - the monitor (`:1073`);
  - `cancel_job` (`:1327`);
  - `_collect_completions` (`:2760`).
- **Cancellation and backend walltime are unchanged.**
  - A user stop and a SIGUSR1 walltime shutdown both mark jobs `CANCELLED`,
    which is terminal before and after the fix.
  - On resume, `_resubmit_cancelled_trial` gives a walltime-cancelled trial
    a *new* job id, and the old one stays `CANCELLED`.
  - An optimistic local `CANCELLED` is never overwritten by a later scheduler
    `FAILED`, because `check_job_status` returns early (`:875`).
- **No reload race.** The registry is read from disk only when an agent is
  created (`:314`) or a registry path is set (`:474`), never while a wait is
  in progress.
- **Unchanged statuses.** `PENDING`, `RUNNING` and `UNKNOWN` behave as before.
- **The only behavior change** is for direct API callers:
  - `wait_for_jobs` now returns promptly for failed jobs;
  - `postprocess_job` on a failed job now raises its existing `ValueError`
    instead of hanging.

  That is the behavior the code was written for.

**Tests.**
- `tests/test_async_simagent_paths.py::test_wait_for_jobs_returns_promptly_for_simulation_failure`
  - Remove the strict `xfail`.
  - Replace the wall-clock check (`< 0.3 s`) with a behavioral one: call
    `wait_for_jobs(["j1"])` with **no** timeout inside
    `asyncio.wait_for(..., timeout=10)`, and assert that it returns
    `{"j1": JobStatus.SIMULATION_FAIL}`.

    With the bug present, the outer timeout fires instead. The point is to
    avoid another wall-clock assertion like the one that made CI flaky.
- Add a test: `postprocess_job` on a `SIMULATION_FAIL` job raises
  `ValueError` mentioning `SIMULATION_FAIL`, again bounded by
  `asyncio.wait_for`.
- Add a parametrized test: `wait_for_jobs` returns for every status in
  `TERMINAL_STATUSES`, and times out for `PENDING` and `RUNNING`.

---

## Bug 2: the shipped example submit config does not load

**Symptom.** `smaug submit-backend ... --submit-config
examples/toy_cli/submit_opt_branin.yaml` fails with `'module_loads' must be a
list`.

**Root cause.** In `examples/toy_cli/submit_opt_branin.yaml:23`, the key
`module_loads:` is followed only by commented-out entries, so YAML reads it
as `null`. `load_submit_config` (`sbatch_generator.py:84-85`) accepts only a
list. Other optional mapping or list keys a user might leave empty the same
way include `env_vars` (`:86-87`).

**Fix (decided): both parts.**
1. Make the loader tolerant. After merging the defaults
   (`sbatch_generator.py`, around `:60-80`), treat an explicit `null` as the
   empty default for `module_loads` (to `[]`) and `env_vars` (to `{}`). A
   key left empty in YAML then means "none", which is what users expect.
2. In the example, write `module_loads: []` and keep the commented items
   below it as guidance, so the shipped file is valid even with older
   loaders.

Doing both means the example is valid on its own, and users who leave either
key empty in their own configs no longer hit the error.

**Tests.**
- `tests/test_cli_backend_paths.py::test_submit_config_yaml_roundtrip_matches_example`:
  remove the strict `xfail`.
- Add tests that `module_loads: null` and `env_vars: null` load as `[]` and
  `{}`, while wrong types (for example a string) are still rejected.

---

## Bug 3: smaller issues

### 3a. A missing `setup_tool_name` is not detected

**Where.** `optimize_runner.py:507-508` (`main`), `:929-930`
(`resume_main`) and `cli.py:98-99` (`cmd_submit_backend`).

**Root cause.** `str(rs.get("setup_tool_name"))` turns a missing key into the
string `"None"`, which is truthy, so `if not setup_tool_name:` never fires.
The run then fails later with a less helpful "setup tool not registered"
error and a different exit code.

**Fix.** Read the raw value and validate it before converting:

```python
raw = rs.get("setup_tool_name")
if not isinstance(raw, str) or not raw.strip():
    print("Error: run spec missing 'setup_tool_name'", file=sys.stderr)
    return 2
setup_tool_name = raw.strip()
```

This applies at all three sites. A small shared helper is an option, but
keeping the change local matches the surrounding code.

**Tests.** Parametrize the existing missing-`setup_tool_name` tests over
three cases: key absent, `None`, and `""`. Each must return 2 with the
"missing 'setup_tool_name'" message, for `main`, `resume_main` and
`submit-backend`. The current tests only use `""`.

### 3b. A YAML-format `stop.flag` cancels jobs but also logs a read error

**Where.** `optimize_runner.py:696-738` (the stop request) and `:741-766`
(the exit path). The same pattern repeats in `resume_main` at about
`:1037-1107`.

**Root cause.** The stop flag is parsed twice. The first read tries JSON and
falls back to YAML; the second read, on exit, is JSON-only. A YAML flag (or
an empty legacy flag) therefore logs `error_reading_stop_flag` even though it
was handled correctly.

There are two related defects in the second read:
- It calls `payload.get(...)` before its `isinstance(payload, dict)` check,
  so a JSON list raises.
- When `cancel_jobs` is true, it calls `cancel_all_jobs` a **second** time
  (the first call is at `:728-731`). That is harmless, because `cancel_job`
  returns early for terminal jobs, but it adds redundant events.

**Fix.**
- Factor a single `_read_stop_flag(path) -> tuple[bool, str]` helper. It tries
  JSON, falls back to YAML, accepts only a mapping, and defaults to
  `(False, "user")`.
- Use the helper once per stop. Record that the stop path already handled
  cancellation (for example in a local `cancel_handled` flag), so the exit
  path neither re-reads the flag nor cancels twice. The exit path still
  handles a flag that appears in the same tick the run finishes.
- Apply the same change in `resume_main`.

**Tests.** Update `test_optimize_runner_paths.py`:
- The YAML-flag case must no longer expect `error_reading_stop_flag`.
- A JSON-list flag is treated as "no directive" without an error event.
- `cancel_all_jobs` runs exactly once per stop. Check this with a
  monkeypatched counter.

### 3c. `status.json` loses `stopped` and `cancelled_jobs` after a stop

**Where.** `optimize_runner.py:734-738`, which writes
`status["stopped"] = True` and `status["cancelled_jobs"] = ...`. The final
write at `:768+` then rebuilds `status` from `opt_agent.status_dict(run)`,
which drops both keys. `resume_main` has the same pattern.

**Fix.** Keep the stop details in local variables and add them to the final
write as well (`stopped`, `cancelled_jobs` and also `cancel_reason`), so
`smaug status` and the analysis skills can see that a run was stopped rather
than completed.

**Tests.** Extend the backend stop-flag tests to assert that `status.json`
ends with `stopped: true`, `cancelled_jobs` set to the directive, and
`finished_at` present.

### 3d. `AsyncSimAgent` log handlers pile up

**Where.** `async_simagent.py:317-323`. Each `AsyncSimAgent()` adds a new
`StreamHandler`, bound to the `sys.stderr` of that moment, to the shared
`"AsyncSimAgent"` logger, and never removes it. `AsyncSimOptAgent` only calls
`getLogger` and is not affected; my earlier bug list wrongly said "each
agent".

**Impact.**
- **Production:** a production orchestrator creates one agent per process,
  so there is no impact.
- **Many agents in one process** (notebooks, scripts, the test suite): every
  log line is printed once per agent ever created.
- **Under pytest:** old handlers point at closed capture streams, which caused
  the "I/O operation on closed file" noise. `tests/conftest.py`
  (`contain_background_activity`) currently works around this.

**Fix (decided): add the guard.** Attach the handler only once. Add it only if the logger has no
handler of its own yet. Mark it, for example with a `_smaug_handler`
attribute, so the check can't be fooled by a handler the user added, and
leave everything else to the application's logging configuration:

```python
self.logger = logging.getLogger("AsyncSimAgent")
if not any(getattr(h, "_smaug_handler", False) for h in self.logger.handlers):
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(...))
    handler._smaug_handler = True
    self.logger.addHandler(handler)
self.logger.setLevel(logging.INFO)
```

Not chosen: attaching no handler at all and leaving configuration to the CLI
and runner entry points. That would change what users see in existing scripts
and needs a broader decision about logging.

**Tests.**
- Constructing three agents leaves exactly one SMAUG handler on the logger.
- A record logged afterwards is emitted once.
- The conftest workaround can stay as defense in depth.

---

## Bug 4 (found 2026-12-18 while fixing 3b): an old `stop.flag` stops every resume

**Symptom.** Resuming any run that was stopped does nothing. The new run
logs `run_resumed`, then `run_stop_requested` in the same second, and
finishes without running a single new trial. This affects a user stop
(`smaug stop`) and the backend walltime shutdown (SIGUSR1), in both `resume`
and `resume-backend`.

**Reproduced** with the toy tools (`total_evals: 8`, simulations of 1 s, then a
resume with `total_evals: 10`):

| How the run stopped | Before resume | After resume | Events after `run_resumed` |
|---|---|---|---|
| `smaug stop` | 3 completed | 3 completed | `run_stop_requested \| cancel_reason=user` |
| `kill -USR1` (walltime) | 3 completed, 2 cancelled (walltime) | unchanged, and no resubmission | `run_stop_requested \| cancel_jobs=True \| cancel_reason=orchestrator_walltime`, then the jobs are cancelled again |

**Root cause.** Nothing ever deletes `stop.flag`. It is written by
`smaug stop` (`cli.py:484-491`) or by the signal handler
(`optimize_runner.py:88-104`), and read by the run loops (`main` `:700-769`,
`resume_main` `:1043-1110`). It stays in the run directory after the stop.
The resumed loop finds it on its first tick and treats it as a new stop
request.

The walltime case defeats the point of the walltime design: the
`orchestrator_walltime` reason exists so that resume resubmits those
trials, but the old flag (with `cancel_jobs: true`) stops the run, and
cancels again, before that work happens.

**Fix options.** This is a decision for you.

1. **Consume the flag when it is handled (recommended).** Once a run loop has
   acted on `stop.flag`, rename it to `stop.flag.handled` (overwriting any
   previous one), so the stop request stays in the run directory for
   auditing. Add a `stop_flag_consumed` event.

   A flag written while no orchestrator is running is still honored by the
   next start. For example, `smaug stop` on a resume job that is still
   queued in SLURM keeps it from running.

   The remaining gap: if the orchestrator is killed before it reaches the
   exit path (for example, SLURM hard-kills it after the signal's grace
   period), the flag survives, and the next resume stops again. The
   `run_stop_requested` event then names the old reason, and deleting the
   flag recovers.
2. **Archive any flag at resume start.** `resume_main` renames an existing
   `stop.flag` before its loop starts. This also covers the hard-kill case,
   but it silently discards a stop that was deliberately requested for a
   queued resume job.
3. **Both:** consume when handled, *and* archive at resume start only if the
   flag is older than the last `run_finished` event or the status
   `finished_at`. This covers every case, at the cost of more logic to get
   right.

**Interaction with 3b and 3c.** All three change the same stop-handling code
in `main` and `resume_main`, so they are best done together. The new
`_read_stop_flag` helper (3b) is the natural place to consume the flag.

**Tests.**
- A regression test of the reproduction above: stop, then resume with a
  larger budget, then check that new trials run.
- The same test for a walltime flag: the cancelled trials are resubmitted and
  run.
- Updates to `test_optimize_runner_paths.py`. Its resume stop-flag tests
  currently *pre-write* `stop.flag` into the run directory before resuming,
  which relies on this bug. Those tests will need to write the flag after
  the loop starts, for example from a patched `time.sleep` on the first
  tick.

## Bug 5 (found 2026-12-18 while testing Bug 4): a walltime resume hangs

**Symptom.** After the Bug 4 fix, resuming a walltime-stopped run gets
further: it resubmits the cancelled trials. But it then makes no progress at
all. The regression test showed `completed: 0` for more than 50 s until it was
killed. Bug 4 hid this, because those resumes used to stop on their first tick.

**Root cause: a cross-event-loop race on the job monitor.**
1. `resume_main` runs `opt_agent.resume_run(...)` under its own
   `asyncio.run(...)` (`optimize_runner.py`, around `:1109`).
2. Inside it, `_resubmit_cancelled_trial` submits jobs, and `submit_job`
   starts the job monitor *on that event loop* (`async_simagent.py:851`).
3. `resume_run` then starts orchestration in a background thread with a new
   loop. `_bg_coro` calls `owning.start_job_monitor()`
   (`async_simoptagent.py:2117`), but `start_job_monitor` only creates a task
   if the existing one is `None` or done (`async_simagent.py:1042`). The old
   task, owned by the resume loop, is still pending at that moment, so no
   monitor is started on the orchestration loop.
4. `resume_main`'s `asyncio.run` then finishes and cancels the old task. The
   log shows `Job monitor cancelled` *after* `Orchestration started`.
5. No monitor polls the resubmitted jobs, so they never complete. A new
   submission would restart the monitor, but none happens when the
   resubmitted jobs already fill `max_concurrent_jobs`. That is the usual
   walltime case: a full pool is cancelled, then resubmitted.

**Fix (proposed).** In `AsyncSimAgent.start_job_monitor`, also treat a monitor
task that belongs to a different event loop as not running:

```python
task = self._job_monitor_task
if task is None or task.done() or task.get_loop() is not asyncio.get_running_loop():
    self._job_monitor_task = asyncio.create_task(self._monitor_jobs(...))
```

A task from another loop can never be awaited or relied on from the current
one, so starting a fresh monitor is always correct. This also covers the
`submit_job` path (`:851`).

**Verified.** With this change applied temporarily (then reverted pending
approval), both stop-then-resume regression tests passed in 7.8 s.

**Tests.**
- Un-skip `test_resume_after_walltime_stop_resubmits_cancelled_trials`
  (`tests/test_e2e_toy_cli.py`), which is skipped until this fix lands.
- Add a unit test: a monitor task created on one loop (`asyncio.run`) does not
  stop `start_job_monitor` from starting a new one on another loop.

## Bug 6 (found 2026-12-19 from the PR #4 CI failure): a stop can miss a just-submitted job

**Symptom.** CI run `50432807490` (PR #4, commit `c29f7ef`) failed
`test_resume_after_walltime_stop_resubmits_cancelled_trials` with "the
walltime stop should have cancelled in-flight jobs". In that run SIGUSR1
arrived just as job 6458 was launched. No cancel was logged, the job kept
running, and it finished during the resumed run. Under CPU load the test
failed 1 time in 15 locally.

**Reproduced deterministically** (a throwaway script outside the repo), by
widening the window below to 0.3 s and raising SIGUSR1 inside it. Result:
`cancelling_simulation_jobs` and `simulation_jobs_cancelled` were logged, but
the job ended `PENDING`, never cancelled, and its process outlived the
orchestrator.

**Root cause.**
- `_submit_one` (`async_simoptagent.py`) first calls `submit_job`, which
  launches the job and records it as active in the registry. Only then does
  it create the `TrialRecord` and call `run.register_trial(tr)`.
- `cancel_all_jobs` (`async_simoptagent.py:1557-1587`) only walks
  `run.trials` with status `PENDING`/`RUNNING`.
- A stop that lands between the two steps (handled on the main thread, while
  submission runs on the orchestration thread) therefore cannot see the job.
- Per-trial exceptions in `cancel_all_jobs` are also swallowed without a log
  (`except Exception: pass`).

**Impact.**
- **Production:** the window is short (two synchronous steps on the
  orchestration thread), but a walltime or user stop with `cancel_jobs` can
  leave one job running on the cluster after the orchestrator exits.
- **Tests:** the regression test's trigger ("the registry shows active jobs")
  fires right after `submit_job`, so it aims straight at this window. That is
  why it fails intermittently.

**Proposed fixes.** These need approval.

1. **Product.** After walking `run.trials`, `cancel_all_jobs` also cancels any
   job still active in `run.owning_agent`'s registry, with the same reason, so
   a job whose trial isn't registered yet is not missed. `cancel_job` already
   returns early for jobs that are already finished. The swallowed exception
   gets a warning log.
   - Confirmed: resume rebuilds trials from the registry (`resume_run`
     walks `completed_jobs` and `active_jobs`), so the cancelled job becomes a
     `CANCELLED` (walltime) trial and is resubmitted. The new test checks this
     end to end.
2. **Test.** Trigger the stop only once `status.json` reports `in_flight > 0`.
   `in_flight` is counted from `run.in_flight`, which is set after
   `register_trial`. The test then checks the scenario it is meant to check:
   a walltime stop with registered in-flight trials. A separate deterministic
   test (patching `register_trial`, as in the reproduction) covers Bug 6.

## Bug 7 (approved 2026-12-19): job state races between threads

This was formerly recorded as an "Observation" (a cancelled job marked
`SIMULATION_FAIL`). Fixing it is approved.

**Root cause.** Two threads mutate one `AsyncSimAgent`'s job state with no
shared lock:
- the stop path (`cancel_all_jobs`, then `cancel_job`, on the main thread);
- the job monitor (on the orchestration thread's event loop).

The existing `_registry_lock` is an `asyncio.Lock`, which only coordinates
tasks on one event loop. The concrete races are:
1. `cancel_job` kills the job (`_issue_cancel`) *before* marking it
   `CANCELLED`. A monitor poll in between sees the dead process (the toy tool
   reports `FAILED`) and records `SIMULATION_FAIL`. `cancel_job` then
   returns early, because the job already looks finished.
2. `check_job_status` checks `is_terminal()` only before the status-tool
   call, then assigns the tool's result unconditionally (`:907`). This can
   overwrite a `CANCELLED` set during the call.
3. The monitor moves a finished job with `del self._active_jobs[job_id]`
   (`:1132`), and `cancel_job` moves it with `del` too (`:1371`). Whichever
   runs second raises `KeyError`, which kills the monitor.
4. `_save_job_registry` builds dict comprehensions over both maps while the
   other thread may insert or move jobs ("dictionary changed size during
   iteration"). The error is caught, so the save is silently skipped.
   `get_job_info` checks membership and then indexes, which can also race.

**Fix.**
- Add an agent-wide `threading.RLock` (`_state_lock`). Use it for every read
  and write of `_active_jobs` / `_completed_jobs` and for status
  transitions. Hold it only for quick in-memory steps, never across a tool
  call or an `await`.
- `cancel_job`: under the lock, re-check for a terminal status, mark
  `CANCELLED` (end time, reason) and move the job to completed. *Then* issue
  the scheduler cancel, then save. The documented two phases swap order. Both
  still always happen, so the semantics are otherwise unchanged.
- `check_job_status`: after the tool returns, apply the result under the lock
  only if the job is still not terminal; otherwise return the status that is
  already set.
- Monitor: snapshot active ids under the lock, look jobs up with `.get`, and
  move jobs with `pop(job_id, None)`, so a job already moved by `cancel_job`
  is skipped.
- `_save_job_registry`: build the snapshot and write the file under the
  lock, so two threads can't interleave writes into a corrupt file. The write
  is small; this changed from the original "write outside the lock" during
  implementation. `get_job_info`, `list_active_jobs` and `list_completed_jobs`
  read under the lock. The job inserts in `setup_job` and `submit_job` take
  the lock.

**Trade-off.** If a job finishes at the same instant it is cancelled, the
cancel wins, and the job is recorded `CANCELLED` with the stop's reason. A
walltime cancel resubmits that trial on resume, so the only cost is
recomputing it. I chose this because "cancel requested" is the deliberate
action.

**Tests.**
- The overwrite race, deterministic: a status tool that blocks until
  `cancel_job` has run, then returns `FAILED`. The job must stay `CANCELLED`
  with its reason.
- The mark-first order: a cancel tool that records the job's status at the
  moment it is invoked, which must already be `CANCELLED`.
- A monitor move after `cancel_job` has already moved the job: there is no
  `KeyError`, and the monitor keeps running.
- The full suite, run repeatedly and under CPU load.

## Steps (in order)

1. Bug 1: source fix, the reworked xfail test and the new tests.
2. Bug 2: loader and example, plus tests.
3. Bug 3a: the three validation sites, plus tests.
4. Bugs 3b, 3c and 4 together, since they touch the same stop-flag code in
   `main` and `resume_main`, plus tests. **On hold until the Bug 4 fix option
   is chosen.**
5. Bug 3d: logger handler guard, plus tests.

## Verification

After each step:
- `pytest` (the CI command, with coverage) passes, run at least twice. No
  `xfail` remains for a fixed bug. A strict xfail that starts passing fails
  the suite, which is what forces its removal.
- `ruff check`, `ruff check --preview` and `ruff format --check` pass.
- Coverage stays at or above its current 95%.

For bug 2, also run `smaug submit-backend` against the example with a fake
`sbatch` (as the tests do), to confirm the example loads end to end. Real
SLURM submission is not tested.

## Decisions (resolved 2026-12-18)

- **Bug 2:** fix both the loader (accept `null` for `module_loads` and
  `env_vars`) and the example (`module_loads: []`).
- **Bug 3d:** add the handler guard.

## Progress (2026-12-18)

| Bug | State | Tests |
|---|---|---|
| 1 `wait_for_jobs` hang | Fixed (`is_terminal()`, docstring) | The xfail became a behavioral test, plus every terminal status and `postprocess_job` on `SIMULATION_FAIL`. All 6 checks fail on the old code. |
| 2 example submit config | Fixed (loader maps `null` to empty, example uses `module_loads: []`) | The xfail was removed (path now independent of the CWD), plus a test for empty blocks |
| 3a missing `setup_tool_name` | Fixed at all 3 sites | Absent, null, empty and blank cases for `main`, `resume_main` and `submit-backend`. 9 of 12 fail on the old code; "empty" was already caught. |
| 3d log handlers | Fixed (marker-attribute guard) | One handler after 3 agents, and a record printed once (this one fails on the old code). Handlers the application adds are left alone. |
| 3b, 3c, 4 stop flag | Fixed ("consume when handled": `stop.flag.handled`, single read and cancel, stop details kept in `status.json`) | Stop-flag tests updated, plus a user-stop-then-resume regression test (passes). The walltime-resume test is skipped until Bug 5 is fixed. |
| 7 job-state races between threads | Fixed (agent-wide `threading.RLock`; `cancel_job` marks before killing; `check_job_status` won't overwrite a terminal status; monitor/move/save/lookup are lock-safe; a failed postprocess no longer overwrites a cancel) | 3 deterministic gated-tool tests (all fail on the old code). Real walltime stop/resume repeated 5 times: no `SIMULATION_FAIL`, all resumes 10/10. Full suite 3/3, plus 1 run under load. |
| 6 stop misses a just-submitted job | Fixed (`cancel_all_jobs` also cancels active registry jobs without a trial, over a snapshot of `run.trials`, and logs failures) | A deterministic test (stop between submit and register) fails on the old code. The walltime-resume trigger now waits for `in_flight > 0`. Under full CPU load: 15/15. |
| 5 walltime resume hangs | Fixed (`start_job_monitor` replaces a monitor task from another event loop) | Unit test for a task pending on another loop (fails on the old code), and the un-skipped walltime-resume test passes 10/10 |

Not changed: `agents/skills/shared/reference/examples.md:115` has the same
all-comments `module_loads:` pattern. The loader fix makes it load, so the
file was left as is.

### Final verification (2026-12-18)

- **Full suite (CI command):** 4 runs in a row, 489 passed, 1 skipped (the
  network-only bridge install test), 95% coverage. Ruff is clean.
- **Regression tests:** both stop-then-resume tests passed 10/10 when
  repeated.
- **Manual run with real `smaug` processes:**
  - `smaug stop` then `smaug resume`: 3/8 at the stop, 10/10 after the resume.
  - `kill -USR1` (walltime) then `smaug resume`: 3/8 at the stop, the
    cancelled trial was resubmitted, and 10/10 after the resume.

## Observation (now Bug 7; see above)

**A cancelled job can be marked as a failure by a race.** In one manual
walltime run, one of the two in-flight jobs ended as `SIMULATION_FAIL`
instead of `CANCELLED (orchestrator_walltime)`, so it was not resubmitted.

Likely cause, inferred from the code and not confirmed:
- On a stop, `cancel_all_jobs` runs on the main thread, while the job monitor
  is still polling on the orchestration thread.
- `check_job_status` checks `is_terminal()` only *before* calling the status
  tool (`async_simagent.py:875`). If the job is killed during that call, the
  tool's result (the toy tool reports `FAILED` for a killed process) then
  overwrites the `CANCELLED` mark (`:907`).

Impact:
- With SLURM, a scancelled job is reported as `CANCELLED`, so the overwrite
  should mostly be harmless.
- With status tools that report killed jobs as failed (such as the toy tool),
  a walltime-cancelled trial can be misclassified and dropped from the
  resubmission.

Possible fix, for a later plan: skip the status update when the job became
terminal while the tool was running.
