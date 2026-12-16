# Autonomous Data Analysis

Autonomous Data Analysis is a Python project for deterministic data profiling with an optional LLM-generated interpretation. Agent 1 is the current end-to-end workflow: it ingests structured files, profiles and validates them, detects table relationships and quality findings, saves run artifacts, and can request an evidence-grounded interpretation.

## Current progress

### Agent 1 workflow

- Discovers and loads CSV, tab-separated TSV, and Excel (`.xls`, `.xlsx`, `.xlsm`) files. Directory discovery is non-recursive.
- Profiles multiple tables with numeric, categorical, and datetime statistics, logical type inference, missingness, uniqueness, duplicate-row/column analysis, and candidate keys.
- Detects key-based table relationships using complete candidate keys, compatible naming, and measured child coverage. Relationships are classified as confirmed, likely, or possible; approximate measurements are explicitly labeled and cannot be confirmed from sampling alone.
- Builds and validates a versioned profiling report. Optional cleaning can be enabled through the workflow configuration; it is disabled by default.
- Provides a Streamlit interface for uploads, workflow progress, profile and interpretation results, findings, and JSON artifact viewing/download.
- Displays an interactive relationship diagram generated from the profiling report. It supports panning, zooming, and selecting tables or relationships to inspect their keys, cardinality, and confidence.
- Supports a mock LLM provider for local use and an optional Gemini provider for Markdown interpretation. Provider requests have configured timeouts and retry limits; a failed interpretation does not discard a successfully generated profile.

Other analytics/agent modules exist in the repository, but Agent 1 is the currently integrated profiling and interpretation workflow; the project is not yet a complete end-to-end multi-agent analytics platform.

## Project layout

```text
agents/          Agent implementations and related components
config/          LLM and workflow configuration
data/            Optional local input data
llm/             Interpretation service, contracts, and providers
orchestration/   Agent 1 workflow coordination
schemas/         Profiling and interpretation report contracts
tests/           Unit and integration tests
tools/            Data loading, profiling, relationships, quality, and artifacts
output/          Locally generated run artifacts (ignored by Git)
app.py           Streamlit Agent 1 interface
```

## Setup

Use Python 3.11 or newer, create a virtual environment, and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the application

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Upload one or more related CSV, TSV, or Excel files. The app writes a separate `output/run_<id>/` directory for each run. Depending on the workflow result and configuration, artifacts can include:

- `profiling_report.json` and the compatibility artifact `profiling_metadata.json`
- `run_manifest.json`
- `interpretation_context.json`, `interpretation.json`, and `workflow_metadata.json`
- Optional cleaning logs and cleaned tables

The UI shows the deterministic profile and relationship diagram when a report is available. If interpretation fails, the workflow reports the failure and preserves successful profiling artifacts.

## LLM configuration

The default `mock` provider works without credentials or network access. To use Gemini, configure the following in a local root `.env` file:

```text
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-key
GEMINI_MODEL=your-model
```

Optional request controls include `LLM_TIMEOUT_SECONDS`, `LLM_TOTAL_REQUEST_TIMEOUT_SECONDS`, and `LLM_MAX_RETRIES`. Never commit `.env` files or API keys. Provider configuration and secrets are not displayed in the UI.

Gemini is called only when an application workflow requests an interpretation; importing the application or opening the UI does not itself send provider requests. The interpretation service sends a minimized profiling context, validates the Markdown response, and saves application-generated metadata alongside it. The provider may be rate-limited or unavailable, in which case deterministic profiling results remain available.

## Tests

Run the unit and non-dataset tests with:

```powershell
python -m pytest -q -k "not agent1_foundation_on_olist"
```

The Olist integration test requires the five Olist CSV files placed locally under `data/input/olist/`. With those files available, run it with:

```powershell
python -m pytest tests/test_agent1_foundation.py -v -s
```

Excel tests may require an appropriate Pandas engine, such as `openpyxl` for `.xlsx` files or `xlrd` for supported `.xls` files.

## Generated files and Git

Run outputs are stored under the repository-level `output/` directory and are ignored by `.gitignore`. This change removes previously tracked run artifacts from Git while keeping their local files intact; commit and push it to stop those artifacts from appearing in future GitHub updates. Previously committed versions remain in Git history. Newly generated reports and interpretation output stay local.
