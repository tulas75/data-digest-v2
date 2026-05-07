# data-digest-v2 — Rebuild Roadmap

> Self-contained kickoff document. A fresh Claude Code session can start the project from this file alone. The legacy reference repo lives at `~/Projects/data-digest-pipeline` (read-only — patterns yes, code no).

---

## Context

The legacy pipeline (Data Digest Pipeline) grew organically: an agentic analyzer accreted profile generation, sub-task orchestration, a static converter, queue management, sharing, and 51 hand-crafted profiles. It is built around assumptions that hurt reproducibility and small-LLM operation:

- LLM agents generate analysis code at runtime (multi-agent `CodeAgent` orchestration via smolagents).
- Master prompts run ~3K tokens; agent descriptions add another ~1.5K each. Small models (7–13B) lose tokens mid-prompt.
- Profile generation makes 7–9 LLM calls per profile; each run makes 5–15 more, all dependent on JSON-mode reliability.
- The static converter exists to capture and rewrite agent code into deterministic Python — i.e. as a **post-hoc patch for a non-deterministic core**.

User decisions (locked):

1. **Primary goal**: reproducibility & determinism — same input → same output by design.
2. **Target LLM strategy**: mixed — small/local model for glue calls, stronger model for narrative only.
3. **Architecture**: template-first, no agent loop. smolagents dropped.
4. **Mandatory features**: profile generator + (later) standalone-script export.
5. **PostgreSQL**: kept (real deployments need DB).
6. **Migration**: start fresh, no porting of the 51 existing profiles. They become reference only.
7. **Repo**: this clean repo (`~/Projects/data-digest-v2`), separate from the legacy one.
8. **Standalone export**: deferred to a later phase (not v1).

The rebuild's core inversion: **today the LLM writes deterministic code as a side effect of running an agent; tomorrow the LLM picks/parameterizes deterministic code from a curated primitive library.** Determinism becomes a property of the architecture, not a cleanup pass.

---

## User requirements

| # | Requirement |
|---|---|
| UR-1 | Run a named profile against a CSV file or PostgreSQL source. |
| UR-2 | A profile is a **declarative spec** (YAML, with Python-dict equivalent) listing sub-tasks, each invoking a primitive with explicit parameters. |
| UR-3 | Sub-tasks support `depends_on` for DAG-ordered execution; outputs of upstream tasks are passed to downstream tasks as typed inputs. |
| UR-4 | Output is an **HTML report** with charts, tables, a structured findings section, and an LLM-written narrative summary. |
| UR-5 | The pipeline must be **runnable end-to-end with no LLM at all** when profile params are fully explicit and narrative is disabled. |
| UR-6 | A **profile generator** can propose a complete profile spec from a dataset (+ optional free-text intent) in ≤ 2 LLM calls. The output is editable YAML the user reviews before running. |
| UR-7 | A **primitive library** exposes a small set of analysis primitives (~10) covering: data prep, descriptive stats, correlation, group comparison, segmentation (kmeans), forecasting (ARIMA/Prophet), outlier detection (IQR/Z-score/IsolationForest), trend detection, time-series profiling. |
| UR-8 | LLM calls must be **isolated and structured**: each call has a single, well-bounded purpose (parameter-fill, classification, or narrative). All structured calls return a Pydantic-validated object. |
| UR-9 | Glue calls (parameter-fill, classification) target a **small model** (≤ 13B). The narrative call may target a stronger model. Models configurable per call. |
| UR-10 | The system supports both **PostgreSQL** (with explicit, parameterized queries — no LLM-generated SQL at runtime) and **CSV/Parquet** sources behind a unified `DataSource` interface. |

---

## Acceptance criteria

| # | Acceptance criterion |
|---|---|
| AC-1 | Running the same profile twice on the same dataset, with the same seed and narrative disabled, produces **byte-identical structured findings JSON** and identical chart files. |
| AC-2 | Total tokens for a typical 4–5 sub-task profile run: **≤ 4K input + ≤ 2K output** (with narrative enabled, default model). |
| AC-3 | **No single LLM prompt exceeds 1.5K tokens.** |
| AC-4 | All glue LLM calls succeed on **Qwen3.5-9B-Q4_K_M.gguf** (or a comparable 7–13B) for the v1 example profiles. |
| AC-5 | A profile spec for a typical 4–5 sub-task profile is **≤ 50 lines of YAML** and human-readable without docs. |
| AC-6 | **Determinism switch**: setting `narrative.enabled=false` causes the entire run to make **zero LLM calls**. |
| AC-7 | TDD coverage: every primitive has unit tests; every shipped profile has a smoke test; the orchestrator has integration tests using a mock LLM. |
| AC-8 | The profile generator produces a valid `ProfileSpec` (Pydantic-validated, runnable) in **≤ 2 LLM calls and ≤ 30 s** wall time. |
| AC-9 | The HTML report renders correctly with charts, tables, and metric cards in modern browsers; rendered HTML has a **snapshot test**. |
| AC-10 | Reproducibility manifest: every run writes a `run_manifest.json` containing input source hash, profile spec hash, dependency versions, seed, and a hash of structured findings — sufficient to verify identical reruns. |

---

## Locked decisions (kickoff inputs)

| Item | Decision |
|---|---|
| Repo path | `~/Projects/data-digest-v2` (this repo) |
| Default narrative model | LiteLLM `deepseek/deepseek-chat` (DeepSeek hosted) |
| Default glue model | LiteLLM OpenAI-compatible pointing at a local llama.cpp server, model id `openai/Qwen3.5-9B-Q4_K_M.gguf`. `api_base` configurable via env (e.g. `OPENAI_API_BASE=http://localhost:8080/v1`). |
| Shipped v1 example profiles | 5 generic templates only: `descriptive_overview`, `correlation_drivers`, `segmentation_kmeans`, `time_series_forecast`, `outlier_audit`. No domain-specific profiles ship; users generate domain ones via `digest generate`. |

**LLM client implications (Phase 4):**
- Provide two pre-wired clients in `digest/llm/client.py`:
  - `narrative_llm()` → LiteLLM `model="deepseek/deepseek-chat"`
  - `glue_llm()` → LiteLLM `model="openai/Qwen3.5-9B-Q4_K_M.gguf"`, `api_base=os.getenv("OPENAI_API_BASE", "http://localhost:8080/v1")`, `api_key=os.getenv("OPENAI_API_KEY", "sk-no-key")`
- Both overridable per-call and per-profile via the `narrative.model` / `params.model` fields in the `ProfileSpec`.
- Required env vars: `DEEPSEEK_API_KEY`, `OPENAI_API_BASE` (if non-default), `OPENAI_API_KEY` (placeholder OK for local llama.cpp).
- llama.cpp server is started separately by the user, e.g. `llama-server -m Qwen3.5-9B-Q4_K_M.gguf --port 8080 --host 0.0.0.0 -c 8192`. Document this in `README.md`.

**Glue prompt budget against the 9B target:**
- Each glue prompt ≤ 1.5K tokens (AC-3) is generous for Qwen3.5-9B at typical 8K context.
- All glue calls use `instructor` (or LiteLLM's native `response_format=json_schema`) with Pydantic schemas; on parse failure, retry once with a "your previous output failed validation" hint, then raise.
- No tool calls. No multi-turn. Each glue call is one round-trip.

---

## Architecture

```
                         ┌──────────────────────────┐
                         │  CLI                     │
                         │   digest run -p NAME ... │
                         │   digest generate ...    │
                         └────────────┬─────────────┘
                                      │
                                      ▼
                         ┌──────────────────────────┐
                         │  Orchestrator            │
                         │  - load ProfileSpec      │
                         │  - resolve DAG           │
                         │  - run primitives        │
                         │  - collect findings      │
                         │  - render report         │
                         └─────┬──────┬──────┬──────┘
                               │      │      │
              ┌────────────────┘      │      └────────────────┐
              ▼                       ▼                       ▼
     ┌────────────────┐    ┌────────────────────┐    ┌────────────────┐
     │  DataSource    │    │  Primitive library │    │  Renderer      │
     │  - CSV         │    │  - prepare         │    │  - Jinja2 HTML │
     │  - Postgres    │    │  - descriptive     │    │  - chart embed │
     │  - Parquet     │    │  - correlate       │    │  - metric cards│
     └────────────────┘    │  - segment_kmeans  │    └────────────────┘
                           │  - forecast_arima  │
                           │  - detect_outliers │
                           │  - compare_groups  │
                           │  - ...             │
                           └─────────┬──────────┘
                                     │
                                     ▼
                         ┌────────────────────────────┐
                         │  LLM layer (LiteLLM)       │
                         │  - glue: param-fill,       │  ← small model (Qwen3.5-9B local)
                         │    classify (structured)   │
                         │  - narrative: 1 call from  │  ← bigger model (deepseek-chat)
                         │    findings → paragraphs   │
                         └────────────────────────────┘
```

### Profile spec sketch (YAML; ≤ 50 lines for typical profile)

```yaml
name: customer_segmentation
description: Segment customers by revenue, frequency, recency.
data_source:
  type: postgres
  query: "SELECT customer_id, region, revenue, orders, last_order FROM customers"
seed: 42
sub_tasks:
  - id: prep
    primitive: prepare
    params: { dropna: true }
  - id: stats
    primitive: descriptive_stats
    depends_on: [prep]
  - id: segment
    primitive: segment_kmeans
    depends_on: [prep]
    params: { k: 4, features: [revenue, orders, recency_days] }
  - id: profile
    primitive: profile_groups
    depends_on: [segment]
narrative:
  enabled: true
  model: deepseek/deepseek-chat
  template: executive_summary
```

### Where the LLM is and isn't used at runtime

| Step | LLM? | Notes |
|---|---|---|
| Load profile, resolve DAG | No | Pure Python |
| Read data | No | DataSource adapters |
| Run each primitive | No | Pure function, deterministic with seed |
| Optional `auto` parameter resolution | Glue (small) | 1 structured call/auto-param if any |
| Render charts and tables | No | matplotlib + Jinja2 |
| Write narrative | Narrative (bigger) | 1 call total, takes structured findings as input |

### Profile generator (separate flow)

- Input: dataset profile (pure Python; idea borrowed from legacy `profile_generator/data_profiler.py`) + optional intent string.
- LLM call 1 (structured): propose a `ProfileSpec` (DAG of primitives with params). Output validated against the Pydantic schema.
- (Optional) LLM call 2: refinement if validator flags issues.
- Output: editable YAML written to disk; the user reviews/edits before running.

### Why drop smolagents

With no agent loop and no runtime code-gen, smolagents' `CodeAgent` and tool-calling abstractions provide no value and impose a >2K-token prompt overhead. We use LiteLLM directly for model dispatch and `instructor` (or LiteLLM's native `response_format=json_schema`) for structured outputs against Pydantic models. This keeps the dependency surface tight and small-LLM-friendly.

### Determinism guarantees (how AC-1 and AC-6 are met)

- Every primitive takes a `random_state` from the profile-level `seed`.
- DataSource snapshots the dataset (or hashes the SQL result) at the start of a run.
- All findings are serialized through a Pydantic model with stable field ordering.
- Charts are rendered with a fixed matplotlib backend and figure config.
- Narrative is the only nondeterministic element; can be disabled or seeded.

---

## Repository layout (target)

```
data-digest-v2/
├── pyproject.toml
├── CLAUDE.md                       # TDD/lint rules (already present)
├── ROADMAP.md                      # this file
├── README.md
├── .gitignore                      # already present
├── digest/
│   ├── __init__.py
│   ├── cli.py                      # Typer entrypoints
│   ├── orchestrator.py             # DAG runner
│   ├── spec.py                     # Pydantic ProfileSpec/SubTaskSpec
│   ├── data_sources/
│   │   ├── __init__.py
│   │   ├── base.py                 # DataSource ABC
│   │   ├── csv_source.py
│   │   ├── parquet_source.py
│   │   └── postgres_source.py
│   ├── primitives/
│   │   ├── __init__.py             # primitive registry
│   │   ├── prepare.py
│   │   ├── descriptive.py
│   │   ├── correlate.py
│   │   ├── segment_kmeans.py
│   │   ├── forecast_arima.py
│   │   ├── detect_outliers.py
│   │   ├── compare_groups.py
│   │   └── profile_groups.py
│   ├── findings.py                 # base Findings model + per-primitive subclasses
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── client.py               # LiteLLM wrapper
│   │   ├── glue.py                 # param_fill, classify (structured)
│   │   └── narrative.py            # 1-call narrative writer
│   ├── render/
│   │   ├── __init__.py
│   │   ├── html.py                 # Jinja2 entry
│   │   ├── charts.py               # matplotlib helpers
│   │   └── templates/
│   │       └── report.html.j2
│   ├── generator.py                # profile-from-dataset (≤2 LLM calls)
│   └── manifest.py                 # run_manifest.json writer
├── profiles/                       # shipped example profiles (YAML)
│   ├── descriptive_overview.yaml
│   ├── correlation_drivers.yaml
│   ├── segmentation_kmeans.yaml
│   ├── time_series_forecast.yaml
│   └── outlier_audit.yaml
└── tests/
    ├── conftest.py                 # mock_llm fixture
    ├── unit/
    │   ├── primitives/...
    │   ├── test_spec.py
    │   ├── test_orchestrator.py
    │   ├── test_data_sources.py
    │   └── test_render.py
    └── integration/
        ├── test_run_descriptive.py
        ├── test_run_segmentation.py
        └── test_generator.py
```

### Reference files in legacy repo (`~/Projects/data-digest-pipeline`) — patterns only, no porting

- `models.py` — model presets pattern (we simplify drastically; keep LiteLLM)
- `profile_generator/data_profiler.py` — pure-Python dataset profiling logic; reuse the *idea*
- `profile_generator/validators.py` — validation rules; reuse the *idea*
- `standalone_partner_comparison_birra.py` — shows what a deterministic output looks like
- `prompts/snippets.py` — shows what *not* to do (snippet sprawl)
- 51 profiles under `profiles/` — reference taxonomy of analysis types

---

## Roadmap (phased)

**Phase 0 — Bootstrap (≈ 0.5 day)**
- `pyproject.toml` (uv-managed). Pin: pandas, scikit-learn, scipy, statsmodels, matplotlib, jinja2, pydantic, litellm, psycopg, instructor, typer, pyyaml. Dev: pytest, ruff, mypy. **No smolagents, no langchain.**
- Ruff + mypy config copied from legacy repo. `CLAUDE.md` already in place.
- CI gate: `ruff check . && mypy . && pytest tests/ -v`.
- `git init`, initial commit.

**Phase 1 — Primitive library + DataSource (≈ 2–3 days)**
- `DataSource` ABC + CSV, Parquet, Postgres adapters. Postgres uses **explicit parameterized queries from the profile spec** — no LLM-generated SQL.
- 8 primitives in `digest/primitives/`. Each: takes `DataFrame` + Pydantic params, returns Pydantic `Findings` + chart bytes.
- Per-primitive unit tests (TDD: red → green → refactor).
- Acceptance gate: `pytest tests/unit/primitives -v` green.

**Phase 2 — Spec + orchestrator (≈ 1–2 days)**
- `ProfileSpec` / `SubTaskSpec` Pydantic models. YAML loader.
- DAG resolver (topological sort, cycle detection).
- Orchestrator collects findings into a typed `RunResults` dict.
- `run_manifest.json` writer (AC-10).
- Integration tests with 1 example profile, no LLM.
- Acceptance gate: AC-1, AC-6 verified on a CSV example.

**Phase 3 — HTML renderer (≈ 1–2 days)**
- Jinja2 template with sections: header, metric cards (`metrics_config`-style), findings tables, charts, narrative slot.
- Chart embedding via base64 PNG.
- Snapshot test for HTML output (AC-9).

**Phase 4 — LLM layer (≈ 2 days)**
- `digest/llm/client.py` — thin LiteLLM wrapper. `narrative_llm()` and `glue_llm()` factories with the locked defaults.
- `digest/llm/glue.py` — structured calls: `param_fill(spec, profile_summary) -> Pydantic`, `classify(value, schema) -> Pydantic`. Each prompt ≤ 1.5K tokens (AC-3). Single retry on validation failure.
- `digest/llm/narrative.py` — single call: structured findings → paragraphs.
- Mock-LLM tests for both call types.
- Acceptance gate: AC-2, AC-3, AC-4 measured against Qwen3.5-9B local on the example profiles.

**Phase 5 — Profile generator (≈ 1–2 days)**
- `generator.py`: `propose_profile(data_source, intent: str | None) -> ProfileSpec`.
- 1 structured call to the glue model with the data profile + intent → `ProfileSpec`.
- Optional 1 retry call if validation fails.
- Writes editable YAML.
- Integration test with mock LLM.
- Acceptance gate: AC-8.

**Phase 6 — CLI (≈ 0.5 day)**
- `digest run -p PROFILE [--source ...] [--no-narrative]`
- `digest generate --source ... [--intent "..."]`
- `digest list` — lists shipped profiles.
- Smoke test: full run on a sample CSV.

**Phase 7 — Validation against legacy (≈ 1–2 days)**
- Pick 3 representative analyses from the legacy system (e.g. one descriptive, one segmentation, one anomaly).
- Run the same datasets through both pipelines.
- Confirm: structured findings agree within tolerance; new pipeline is reproducible (AC-1) and dramatically cheaper (AC-2).
- Document migration guidance for legacy users.

**Phase 8 — Deferred (post-v1)**
- Standalone-script export (trivial in this architecture: emit a Python script that calls primitives in DAG order).
- Operational layer (queue / resume / share / notify) — extracted as a separate package if needed.
- TUI / FastAPI surfaces.

---

## End-to-end verification

1. **Determinism**: `digest run -p descriptive_overview --source data.csv --no-narrative` twice; diff `findings.json` and chart files — must be byte-identical.
2. **Small-LLM smoke**: `digest run -p segmentation_kmeans --source data.csv` with the default glue+narrative wired to local Qwen3.5-9B and hosted DeepSeek; check the run completes without parsing errors.
3. **Token budget**: inspect `run_manifest.json` token counts; verify AC-2 holds.
4. **Generator**: `digest generate --source customers.csv --intent "find which segments drive revenue"` → editable YAML → run it → produces a valid HTML report.
5. **No-LLM mode**: a profile with explicit params + `narrative.enabled=false` runs end-to-end with zero LLM calls (AC-6).
6. **Test suite**: `ruff check . && mypy . && pytest tests/ -v` all green; CI gate.

---

## Kickoff prompt for a new Claude Code session

> Read `ROADMAP.md`. We are building **data-digest-v2**, a clean-slate rebuild of the Data Digest Pipeline at `~/Projects/data-digest-pipeline`. Goal: reproducibility-first, template-first, no agent loop, small-LLM-friendly. Mandatory features: declarative profile spec, primitive library, HTML report, profile generator. smolagents is dropped.
>
> Locked decisions:
> - Narrative LLM: `deepseek/deepseek-chat` via LiteLLM
> - Glue LLM: local llama.cpp serving `Qwen3.5-9B-Q4_K_M.gguf` via OpenAI-compatible endpoint (default `http://localhost:8080/v1`)
> - Ship 5 generic profile templates: `descriptive_overview`, `correlation_drivers`, `segmentation_kmeans`, `time_series_forecast`, `outlier_audit`
> - Postgres support is in v1; standalone-export is deferred to Phase 8
>
> Follow the phased roadmap in this file. Use TDD per `CLAUDE.md`. Legacy repo at `~/Projects/data-digest-pipeline` is reference-only; do not port code, only patterns. Start at **Phase 0**: create `pyproject.toml`, set up the package skeleton, configure ruff/mypy/pytest, and `git init`.

---

## Post-v1 — what shipped after the original Phases 0-8

The roadmap above describes the original v1 build (15 primitives, deterministic-by-design, hermetic-when-LLM-is-disabled). After v1 landed, a quality pass shipped on top to close the legacy `data-digest-pipeline` parity gap. The bullets below summarise what is already in `main` so the rest of this document reflects the *current* state, not just the original kickoff plan.

- **Per-section narrative + executive summary.** `digest/llm/narrative.py` was rewritten to call the narrative model once per analytical task with a salient-numbers payload, plus one final executive synthesiser. Light `**bold**` markers are post-processed to `<strong>` while keeping the rest of the text escaped. `NarrativeResult` carries `executive: str` + `sections: dict[task_id, str]`.
- **Per-primitive renderer registry** in `digest/render/partials.py` with four hooks per primitive: `render`, `cards`, `caption`, `chart_spec`. Significance/effect-size colour cues, KPI cards keyed off curated finding fields, chart figcaptions, light-markdown bolding all flow from there.
- **Five new analytical primitives** (closing legacy parity): `keyword_themes` (deterministic theme extraction), `sentiment_classify` (LLM-glue per-row classifier; carries `findings.deterministic = False`), `composite_index` (weighted mean + NPS), `pairwise_compare` (Mann-Whitney/Welch + Bonferroni/Holm), `group_ranking` (top/bottom-N rollup with strengths/weaknesses). Plus `trend_detection` and `time_series_profile` were added during v1 for UR-7 completeness — **registry total: 15**.
- **CSV `header_label_row`** field with `<abbr title="...">` tooltips for legacy survey CSVs (e.g. `q4` → "Quanto sei soddisfatto/a..."). The generator auto-detects label rows heuristically (≥30% of first non-null cells repeat the column name) and threads `header_label_row: 0` into the emitted spec. `read_csv(skiprows=...)` ensures pandas type inference is not polluted by the labels row.
- **Modern legacy-styled HTML report.** Inter font from Google Fonts, KPI grid, card-based sections, accent-tinted exec summary + per-section narrative, dark/light theme toggle (saved to `localStorage`).
- **Chart.js + chartjs-chart-matrix** replaced matplotlib PNGs entirely. Each renderer emits a Chart.js v4 config; the report embeds it as inline JSON next to a `<canvas>`. `digest/render/charts.py` is gone, matplotlib no longer pinned in `pyproject.toml`. Five primitives gained deterministic stride-subsampled raw-point findings (`forecast_arima.history`, `time_series_profile.series`, `trend_detection.points`, `detect_outliers.points`, `segment_kmeans.points`) so scatter/line shapes survive the move.
- **Manifest `deterministic` flag** aggregates per-task `findings.deterministic` and surfaces a top-level `deterministic: bool` in `run_manifest.json`. False whenever any primitive (today: `sentiment_classify`) is in the spec.
- **Generator hardening.** `_harden_prepare_params` forces `errors: coerce` + `dropna: true` whenever `coerce_dtypes` is non-empty (the LLM consistently forgets and casts crash on NaN). `_harden_numeric_features` drops non-numeric columns from `feature_columns` / `features` / `value_columns` / `columns` for primitives that require numeric inputs (`group_ranking`, `segment_kmeans`, `profile_groups`, `correlate`, `composite_index`). The CLI's `--source` override now merges path-only into the existing source block instead of clobbering it (so `header_label_row` and friends survive the swap).

CI at this point: `ruff check . && mypy . && pytest tests/ -q --tb=short` runs clean across 79 source files with 313 tests passing (6 live-LLM tests gated behind `DIGEST_LIVE_LLM=1`).

---

## Phase 9 — Analytical primitive batch 2 (planned, not yet built)

Six new primitives, each closing a clear gap on the analytical-question matrix. Every one is deterministic, byte-stable across reruns, and uses dependencies already pinned in `pyproject.toml` (pandas, scipy, statsmodels, scikit-learn).

| # | Primitive | Theme | One-line | Closes question |
|---|---|---|---|---|
| 1 | `missingness_profile` | data quality | per-column missing rate + missingness correlation matrix | "is data clean? what's missing together?" |
| 2 | `crosstab` | categorical | contingency + chi-square + Cramer's V (matrix heatmap chart) | "are these two categorical columns related?" |
| 3 | `period_compare` | time-series | aggregate to D/W/M/Q/Y + delta vs prior period or YoY | "how does Q4 compare to Q3?" |
| 4 | `change_point` | time-series | Pettitt break detection per group | "when did this metric shift?" |
| 5 | `rfm_segment` | customer | Recency / Frequency / Monetary quintile scoring + segment labels | "who are my best / at-risk customers?" |
| 6 | `regression` | multivariate | OLS / logistic with coefficients, std errors, p-values, R² | "which features explain the outcome?" |

Each primitive will follow the established pipeline:

- A `Findings` model with `extra="forbid"` + `frozen=True`, sub-models in alphabetical-stable field order so `model_dump_json()` is byte-identical across runs (AC-1).
- A deterministic `run(df, params, *, seed)` returning a `PrimitiveOutput`.
- A render partial in `digest/render/partials.py`: domain-aware table, KPI cards, chart caption, Chart.js spec — registered via the existing `register(PrimitiveRenderer(...))` factory.
- A row in the generator's `_PRIMITIVES_TABLE` so `digest generate` knows the primitive exists; `regression` also gets a new entry in `_NUMERIC_FEATURE_PARAMS` so the existing safety net filters non-numeric features automatically.
- Unit tests under `tests/unit/primitives/test_<primitive>.py` mirroring existing conventions, including the project's standard `hash(findings.model_dump_json())` determinism assertion (per `CLAUDE.md`).

Recommended implementation order (ascending complexity, so each phase keeps the suite green):

1. `missingness_profile` — pure pandas; validates the per-primitive pipeline.
2. `crosstab` — leverages the chartjs-chart-matrix plugin already wired.
3. `period_compare` — deterministic pandas time aggregation.
4. `change_point` — Pettitt is a small numpy block; new vertical-line-overlay chart shape.
5. `rfm_segment` — quintile scoring + scatter with size encoding.
6. `regression` — most surface; piggybacks on the numeric-feature safety net.

**Deferred for a later batch:** `seasonal_decompose` (STL trend/seasonal/residual), `frequency_table` (Pareto + cumulative; partially overlaps `descriptive_stats`), `benford_law`, `distribution_fit`, `duplicate_rows`, `cohort_retention` (large, deserves its own event-stream-shaped batch).

