# Legacy → v2 migration guide

This directory holds v2 ProfileSpec YAMLs derived from legacy
`data-digest-pipeline` profiles. Each YAML targets the same dataset shape as
its legacy source, but expressed declaratively against v2's primitive
library — no agentic code generation at runtime.

## What translates cleanly

| Legacy idea | v2 primitive |
|---|---|
| dropna + dtype coercion + datetime parsing | `prepare` |
| per-column summary stats + histograms | `descriptive_stats` |
| pairwise correlations | `correlate` |
| group-level statistical comparison (t / ANOVA / Kruskal / Mann-Whitney) | `compare_groups` |
| KMeans clustering, output dataframe with `cluster_id` | `segment_kmeans` |
| outlier detection (IQR / Z-score / IsolationForest) | `detect_outliers` |
| explicit-order ARIMA forecast + 95% CI | `forecast_arima` |
| per-group means/std/median + Cohen's d | `profile_groups` |
| stakeholder narrative writeup | `narrative.enabled: true` (1 LLM call) |

## What v2 doesn't have today

The two gaps that came up in `training_satisfaction_analysis.py`:

1. **Linear trend regression over time** — legacy fit a `scipy.stats.linregress`
   per-group on satisfaction-over-`created_at`. v2 has `forecast_arima`
   (predictive) but no "fit a slope and report whether it's significantly
   non-zero" primitive. Adding one is a Phase-1-style addition: it would
   take a value column, a time column, an optional group column, and report
   `slope`, `r`, `p_value`, and a `trend ∈ {improving, stable, declining}`
   classification per group.

2. **Qualitative text analysis** — legacy did keyword extraction, theme
   clustering, and sentiment classification on free-text `q15`/`q17`
   columns. v2 has no text primitive. Adding one would mean either
   bringing in scikit-learn TF-IDF + clustering (deterministic) or making
   another LLM call. Either is a Phase-1-style addition.

3. **Categorical → numeric value mapping** — legacy mapped q16 likert text
   responses (`'molto_probabile'` → 4 etc.) before averaging. v2's `prepare`
   only does dtype coercion via `astype`. Workaround for now: pre-process
   the CSV (one-line pandas `replace`). Could later become a small
   `recode_values` op on `prepare`.

## Coverage trade-offs

The legacy `training_satisfaction_analysis` runs 6 sub-tasks driven by
~3K-token prompts each plus a 5–15 call agent loop. The v2 translation
runs 4 deterministic primitives plus a single ~1.5K-token narrative call.

| Metric | Legacy | v2 |
|---|---|---|
| LLM calls per run | 5–15 | 0 (no narrative) or 1 (with narrative) |
| Reproducibility | none — each run produces different code | byte-identical findings + charts (AC-1) |
| Token cost | several thousand input + output | ≤ 4K input, ≤ 2K output (AC-2) |
| Coverage | 6/6 sub-tasks | 4/6 (missing trend regression + text analysis) |

The temporal-trend and qualitative-feedback chapters in the legacy report
would need either a v2 primitive extension or a separate post-processing
step to reproduce in v2.

## Running the YAML

Against the legacy CSV, with no LLM calls (deterministic, AC-6):

```bash
uv run digest run examples/legacy/training_satisfaction_analysis.yaml \
    --source ~/Projects/data-digest-pipeline/csv/feedback.csv \
    --no-narrative
```

With the narrative call enabled (DeepSeek):

```bash
DEEPSEEK_API_KEY=sk-... uv run digest run \
    examples/legacy/training_satisfaction_analysis.yaml \
    --source ~/Projects/data-digest-pipeline/csv/feedback.csv \
    --with-narrative
```

Outputs land under `runs/<UTC-timestamp>/`:

- `findings/<task_id>.json` — typed Pydantic findings.
- `charts/<task_id>.png` — deterministic PNGs with no metadata noise.
- `run_manifest.json` — spec hash, source hash, package versions, per-task
  findings hashes, combined hash. No timestamp in the manifest body.
- `report.html` — self-contained, no external assets, no scripts.
