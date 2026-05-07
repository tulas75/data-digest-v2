# data-digest-v2

Reproducibility-first, template-first data analysis pipeline. Declarative profiles, deterministic primitives, small-LLM-friendly, interactive HTML reports.

See [ROADMAP.md](ROADMAP.md) for the original design and phased plan.

## Status

v1 is feature-complete against [ROADMAP.md](ROADMAP.md) Phases 0–6, plus a post-v1 quality pass that closes a chunk of the legacy `data-digest-pipeline` parity gap. Fifteen primitives are registered. The HTML report ships interactive Chart.js charts with embedded JSON data, light/dark theming, per-section narratives, and CSV-label tooltips. Determinism (AC-1, AC-6) is exercised by the test suite.

| Phase | State |
|---|---|
| 0 — Bootstrap | done |
| 1 — Primitives + DataSources | done (15 primitives, CSV/Parquet/Postgres) |
| 2 — Spec + orchestrator + manifest | done (manifest carries a `deterministic` flag) |
| 3 — HTML renderer + snapshot test | done |
| 4 — LLM layer (glue + narrative) | done |
| 5 — Profile generator | done |
| 6 — CLI (`run` / `generate` / `list` / `version`) | done |
| 7 — Legacy validation | partial (1 of 3 reference ports landed) |
| Post-v1 — narrative redesign | done (per-section + executive summary) |
| Post-v1 — HTML polish | done (per-primitive partials, significance highlighting, KPI cards) |
| Post-v1 — qualitative & analytical primitives | done (`keyword_themes`, `sentiment_classify`, `composite_index`, `pairwise_compare`, `group_ranking`) |
| Post-v1 — modern report theme | done (Inter font, dark/light toggle, CSV `header_label_row` → `<abbr>` tooltips) |
| Post-v1 — interactive charts | done (Chart.js + chartjs-chart-matrix; matplotlib dropped) |
| 8 — Standalone export, ops layer | deferred (post-v1) |

## Quickstart

The CLI ships as a console script. Activate the venv once per shell and `digest` works directly — no `uv run` prefix needed.

```bash
# One-time setup (creates .venv with the project + dev tooling)
uv sync --extra dev

# Once per shell — puts .venv/bin on $PATH
source .venv/bin/activate

# Now this works directly, from anywhere in the project tree
digest list
digest run descriptive_overview --source data.csv --no-narrative

# Leave the venv when done
deactivate
```

If you'd rather not activate the venv (e.g. CI), every command also works as `uv run digest …`.

## CLI

`digest run` accepts either a shipped-profile name (e.g. `descriptive_overview`) or a path to a YAML file.

```bash
# Run a shipped profile against a CSV. No LLM at all.
digest run descriptive_overview --source data.csv --no-narrative

# Run with the narrative call enabled (requires DEEPSEEK_API_KEY).
DEEPSEEK_API_KEY=sk-... digest run segmentation_kmeans \
    --source data.csv --with-narrative

# Run a custom profile YAML.
digest run path/to/my_profile.yaml --source data.csv

# Direct an output to a specific directory (default: runs/<UTC-timestamp>/).
digest run descriptive_overview --source data.csv --out runs/today

# Generate a runnable profile from a dataset (uses the glue LLM).
digest generate --source customers.csv \
    --intent "find which segments drive revenue"

# List shipped profile templates.
digest list

# Print the package version.
digest version
```

Outputs land under `runs/<UTC-timestamp>/` (or `--out`):

- `findings/<task_id>.json` — typed Pydantic findings, byte-stable across reruns.
- `report.html` — self-contained HTML report. Charts are interactive Chart.js v4 instances initialised from inline `<script type="application/json">` blocks; click legends to toggle datasets, hover for tooltips. Top-right button toggles light/dark theme (saved to `localStorage`).
- `run_manifest.json` — spec hash, source hash, package versions, per-task and combined findings hashes, and a top-level `deterministic` flag (false when any primitive carries `findings.deterministic = False`, e.g. `sentiment_classify`).

## Primitives (15)

Pure-Python deterministic primitives covering UR-7 plus the post-v1 additions:

```
prepare              compare_groups       sentiment_classify
descriptive_stats    profile_groups       composite_index
correlate            segment_kmeans       pairwise_compare
detect_outliers      forecast_arima       group_ranking
trend_detection      time_series_profile  keyword_themes
```

`sentiment_classify` is the only primitive that calls an LLM at runtime; it marks its findings (and the run manifest) as nondeterministic. Every other primitive is byte-stable.

## Profile YAML

A profile spec is a small declarative YAML naming a data source, a DAG of sub-tasks, and an optional narrative configuration. The full anatomy of a real profile lives in [`runs/generated_training_satisfaction.yaml`](runs/generated_training_satisfaction.yaml) — it exercises 9 sub-tasks against the legacy `feedback.csv`, including the full Phase A–D feature set.

Two CSV-side conveniences worth knowing:

- **`header_label_row`** — for legacy survey CSVs whose first data row holds question text (e.g. `q4` → "Quanto sei soddisfatto/a della pertinenza dell'argomento…"), set `data_source.header_label_row: 0` and the loader extracts those labels and surfaces them as `<abbr title="…">q4</abbr>` tooltips throughout the report. The label row is never exposed to primitives as data.
- **Per-task `depends_on: [clean_data]`** — chains the cleaned DataFrame through downstream tasks instead of re-reading the raw source.

## LLM setup (only required for narrative + sentiment_classify)

The pipeline supports two LLM roles, both routed through LiteLLM:

- **Glue** (parameter-fill, classify, sentiment) — small local model, default `Qwen3.5-9B-Q4_K_M.gguf` served by llama.cpp on `http://localhost:8080/v1`.
- **Narrative** — `deepseek/deepseek-chat` via DeepSeek's hosted API. Per-section + one executive summary call.

Required environment variables:

| Variable | Purpose | Default |
|---|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek API key for narrative model | — |
| `OPENAI_API_BASE` | Base URL for the local OpenAI-compatible server | `http://localhost:8080/v1` |
| `OPENAI_API_KEY` | Placeholder key for llama.cpp (any value works) | `sk-no-key` |

Start the local glue server (example):

```bash
llama-server -m Qwen3.5-9B-Q4_K_M.gguf --port 8080 --host 0.0.0.0 -c 8192
```

Setting `narrative.enabled: false` and omitting `sentiment_classify` from your profile makes a run perform **zero LLM calls** end-to-end (AC-6).

## Charts

Each primitive's renderer emits a Chart.js v4 configuration. The report embeds the configuration as an inline JSON block next to a `<canvas>`; a small bootstrap script instantiates one chart per task on `DOMContentLoaded`. Bar, line, scatter, doughnut, and matrix-heatmap chart types are all wired (the matrix heatmap uses [`chartjs-chart-matrix`](https://github.com/kurkle/chartjs-chart-matrix) for `correlate` and `pairwise_compare`).

Library + plugin are loaded from `cdn.jsdelivr.net` alongside the existing Inter font. The report is otherwise self-contained: no other external assets, no inline scripts beyond the theme toggle and the chart bootstrap.

## Legacy migration

See [`examples/legacy/MIGRATION.md`](examples/legacy/MIGRATION.md) for guidance on translating legacy `data-digest-pipeline` profiles to v2 ProfileSpec YAML, including the gap inventory.

## Acceptance verification (AC-4)

The token-budget and small-model acceptance criteria (AC-2 / AC-3 / AC-4) are exercised by the live-LLM integration tests, gated to keep the default suite hermetic. See [`docs/ac4_verification.md`](docs/ac4_verification.md) for the procedure to run them against a real `llama-server` and DeepSeek.

## Layout

See `ROADMAP.md` for the target repository layout. The `digest/` package follows it; minor differences: `digest/render/charts.py` is gone (matplotlib dropped) and `digest/render/partials.py` is new (the per-primitive renderer registry).
