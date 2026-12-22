# SMAUG Documentation

**SMAUG** -- *Simulation Management and Automation Using Generators* -- is a framework
for automating computational simulation workflows on HPC systems using asynchronous
agents.

SMAUG manages the complete lifecycle of expensive simulations:

- **Setup** -- generate parameterized input decks / configuration files.
- **Submit** -- submit jobs to SLURM schedulers on HPC clusters.
- **Monitor** -- track job status asynchronously, without blocking.
- **Post-process** -- extract scalar metrics from simulation outputs.
- **Optimize** -- perform Bayesian optimization over simulation parameter spaces.

It is designed for computational scientists and HPC workflow developers running
parameter studies, design optimization, or uncertainty-quantification campaigns
where individual simulations may take hours to days to complete.

```{toctree}
:maxdepth: 2
:caption: Getting Started

overview
installation
quickstart
```

```{toctree}
:maxdepth: 2
:caption: User Guide

cli
tool_interface
toolpack
bridge
examples
resume
setup_failure_handling
```

```{toctree}
:maxdepth: 2
:caption: Agents

agents/async_simagent
agents/async_simoptagent
surrogate_model
surrogate_model_diagnostics
```

```{toctree}
:maxdepth: 2
:caption: Reference

architecture
tools
api
```

```{toctree}
:maxdepth: 2
:caption: Site-Specific
:glob:

internal/*
```

## Indices and tables

- {ref}`genindex`
- {ref}`modindex`
- {ref}`search`
