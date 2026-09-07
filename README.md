# Autonomous Data Analysis

Autonomous Data Analysis is a modular foundation for an AI-assisted analytics workflow. It is designed to take structured data through ingestion, deterministic profiling, analytics and modeling, quality checks, and report generation, while keeping factual data computation in reusable Python tools.

## Current Status

The repository is currently at the Agent 1 foundation stage. The implemented ingestion and profiling layer includes:

- CSV and Excel source discovery and loading
- Numeric, categorical, and datetime statistics
- Conservative logical type inference
- Missingness, uniqueness, duplicate-row, and duplicate-column analysis
- JSON-ready table and column profiles
- A pytest-compatible Olist integration harness

The agent, orchestration, relationship, anomaly-detection, cleaning, reporting, and Power BI layers are scaffolded for later development and are not yet the completed end-to-end system.

## Project Layout

```text
agents/          Planned specialized analytics agents
config/          Project configuration space
data/            Local datasets and generated output (ignored by Git)
notebooks/       Exploratory notebooks
orchestration/   Planned workflow coordination
schemas/         Planned structured output schemas
tests/           Foundation and future integration tests
tools/           Reusable ingestion, statistics, and profiling tools
```

## Setup

Use Python 3.11 or newer, create an isolated environment, and install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Foundation Test

Place the five Olist CSV files locally under `data/input/olist/`. Dataset files are intentionally excluded from version control.

Run the current foundation harness with:

```powershell
python -m pytest tests/test_agent1_foundation.py -v -s
```

The harness discovers the input files, loads them through `tools.data_loader`, profiles all tables through `tools.profiler`, and checks structural output from the statistics layer without depending on business-specific column names or relationships.

## Dependency Notes

The current foundation requires:

- `pandas` for structured data loading and processing
- `numpy` for deterministic numerical statistics
- `pytest` for the test harness

Excel support may require an appropriate Pandas engine such as `openpyxl` for `.xlsx` files or `xlrd` for supported `.xls` files.

## Data and Secrets

Local datasets, generated outputs, virtual environments, caches, and environment files are ignored by `.gitignore`. Do not commit credentials, API keys, private datasets, or other deployment secrets.
