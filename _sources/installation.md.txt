# Installation

## Requirements

- **Python 3.13** (the project requires `>=3.13,<3.14`).
- [uv](https://github.com/astral-sh/uv) for package management (recommended).
- PyTorch, BoTorch, GPyTorch (for optimization).
- LangChain / LangGraph (for the tool interface).
- SLURM (for HPC job submission, accessed through your tools).

## Install with uv (recommended)

```bash
# Install uv if it is not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create and activate a virtual environment
uv venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install SMAUG in editable/development mode
uv pip install -e .
```

## Install with pip

```bash
python -m pip install -e .
```

After installation the `smaug` console script is available on your `PATH`:

```bash
smaug --help
```

## Verifying the installation

```bash
python -c "from smaug.agents.async_simagent import AsyncSimAgent; \
           from smaug.agents.async_simoptagent import AsyncSimOptAgent; \
           print('SMAUG import OK')"
```

## Building the documentation

The documentation is built with [Sphinx](https://www.sphinx-doc.org/) using the
MyST Markdown parser and the Read the Docs theme.

```bash
# Install the documentation tooling
python -m pip install sphinx sphinx-rtd-theme myst-parser

# Build the HTML docs
cd docs
make html
# Output: docs/_build/html/index.html
```

## Common issues

- **`ImportError: Error importing numpy`** when running `smaug submit`.
  Fix: `module purge; unset PYTHONPATH` (a stale HPC module environment is
  usually the cause).
- **Import errors for your tools** (e.g. `smaug.tools.toy.branin`): make
  sure the project is installed (`pip install -e .`) so it is on the Python
  path.
