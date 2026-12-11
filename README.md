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
- `google-genai` for the optional Gemini provider
- `numpy` for deterministic numerical statistics
- `pytest` for the test harness

Excel support may require an appropriate Pandas engine such as `openpyxl` for `.xlsx` files or `xlrd` for supported `.xls` files.

## LLM Provider Foundation

The LLM provider defaults to `mock`, which runs without credentials or network access. To explicitly use Gemini, configure `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, and `GEMINI_MODEL` in the root `.env`. OpenAI is not implemented yet.

The Gemini provider is only called when application code explicitly creates it through `llm.factory` and invokes `generate`. It does not send profiling reports or make network requests during import or application startup. `LLM_TIMEOUT_SECONDS` limits an individual HTTP attempt; `LLM_TOTAL_REQUEST_TIMEOUT_SECONDS` is the monotonic wall-clock budget for the complete provider operation, including application retries and backoff. If the total setting is omitted, it defaults to `LLM_TIMEOUT_SECONDS`. `LLM_MAX_RETRIES` is the number of application retries after the initial attempt. SDK-level HTTP retries are disabled to prevent nested retry multiplication. Rate limits, timeouts, transient server responses, and network errors can be retried only while the total budget permits; authentication, invalid request, and unsupported-model errors are not retried. A provider-supplied `Retry-After` delay is honored only when it fits inside the remaining budget.

The Gemini Interactions request sends the privacy-minimized interpretation context as JSON in the user input and keeps the analyst instructions separate as the system instruction. Gemini returns human-readable Markdown; Agent 1 does not request the former nested JSON response schema. The application validates that the text is non-empty and within its size limit, then wraps it in `interpretation.json` with application-generated provider, model, status, timestamp, and context-version metadata. The Streamlit UI renders the Markdown and provides the saved JSON artifact for viewing and download.

The profiling report is available as `profiling_report.json`; `profiling_metadata.json` remains available for compatibility. If interpretation fails after profiling succeeds, the workflow reports `partial_success` and preserves the profiling report, manifest, metadata, and any successfully created interpretation context. It does not create `interpretation.json` unless interpretation validation succeeds. A forced process termination may prevent final workflow metadata from being written.

## Agent 1 Interpretation Demo

Install the dependencies, configure the mock provider or Gemini in `.env`, and start the local demonstration UI:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Use `LLM_PROVIDER=mock` for a credential-free local demonstration. To use Gemini, set `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, and `GEMINI_MODEL`. Do not commit `.env` or credentials.

For a bounded local Gemini check, set `LLM_TOTAL_REQUEST_TIMEOUT_SECONDS` and `LLM_MAX_RETRIES` in the local environment, then launch:

```powershell
streamlit run app.py
```

Upload a small CSV first and confirm the Markdown interpretation and `interpretation.json`. If Gemini rejects the request or the configured time budget expires, expect a terminal error and preserved profiling artifacts. Check workflow metadata for the sanitized error category and request timings. Test IMDb after the small CSV; test the larger multi-table Olist input last.

## Data and Secrets

Local datasets, generated outputs, virtual environments, caches, and environment files are ignored by `.gitignore`. Do not commit credentials, API keys, private datasets, or other deployment secrets.
