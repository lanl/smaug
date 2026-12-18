# Overview

## What SMAUG is

SMAUG (*Simulation Management and Automation Using Generators*) provides
production-ready asynchronous agents for managing the complete lifecycle of
expensive HPC simulations. The framework is code-agnostic: any simulation code
that can be wrapped in Python functions (LangChain `@tool` callables) can be
driven by SMAUG.

## Primary users

1. **Computational scientists / engineers** running physics simulations
   (hydrodynamics, materials science, etc.) who need to explore large parameter
   spaces, optimize design parameters, manage many concurrent SLURM jobs, and
   resume interrupted campaigns.
2. **HPC workflow developers** building automated pipelines who need programmatic
   APIs, persistent state management, and CLI tools for production deployment.

## Design goals

1. **Maximize HPC resource utilization** by keeping compute nodes busy with a
   steady pool of concurrent jobs.
2. **Enable efficient optimization** via Bayesian optimization (BoTorch /
   GPyTorch) with a pending-aware acquisition function.
3. **Provide robust state management** by persisting all job metadata and
   optimization state to disk so runs can be resumed and analyzed.
4. **Support production workflows** through both a programmatic Python API and a
   CLI suitable for SLURM batch scripts.
5. **Maintain simulation-code independence** through a standardized tool
   interface.

## Core agents

SMAUG centers on two asynchronous agent classes.

### `AsyncSimAgent`

The foundational agent for managing individual simulation jobs. It submits jobs,
monitors them in a background asyncio task, runs post-processing on completion,
and persists a durable `job_registry.json`. It exposes a purely *programmatic*
async API (there is no LLM or natural-language layer).

See {doc}`agents/async_simagent`.

### `AsyncSimOptAgent`

The optimization orchestrator built on top of `AsyncSimAgent`. It runs
asynchronous batch Bayesian optimization over a parameter space: submitting an
initial Sobol batch, fitting a Gaussian-process surrogate as results arrive,
proposing new candidates with a pending-aware acquisition function
(`qLogNoisyExpectedImprovement`), and maintaining a target job concurrency until
a budget of successful evaluations is reached.

See {doc}`agents/async_simoptagent`.

## How the pieces fit together

```text
   Run-spec YAML  +  Toolpack YAML
             |
             v
   orchestrator.optimize_runner  (or the `smaug` CLI)
             |
             v
   AsyncSimOptAgent   --- Bayesian optimization loop (GP + acquisition)
             |
             v
   AsyncSimAgent      --- job submit / monitor / postprocess
             |
             v
   Your simulation tools  (setup / submit / job_status / postprocess)
             |
             v
   SLURM  (or another scheduler exposed through your tools)
```

- The **toolpack** ({doc}`toolpack`) declares your simulation tools and agent
  defaults.
- The **run-spec** declares the optimization problem (parameter space, objective,
  budget, concurrency, and per-tool argument dictionaries).
- The **CLI** ({doc}`cli`) and orchestrator run campaigns without any LLM
  overhead, writing `status.json` and `events.log` for monitoring.

## A note on the (removed) LLM interface

Earlier, experimental versions of SMAUG exposed an LLM / prompt-driven interface
(via the `deepagents` package) and deprecated synchronous agents
(`SimulationAgentD`, `SimOptimizerAgentD`). Those have been removed. The current
agents are driven entirely through their Python APIs and the CLI. If you find
references to prompt-driven tools such as `agent_submit_job` or
`start_async_optimization` in old material, they no longer apply.
