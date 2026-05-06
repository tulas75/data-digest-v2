# data-digest-v2

Reproducibility-first, template-first data analysis pipeline. Declarative profiles, deterministic primitives, small-LLM-friendly.

See [ROADMAP.md](ROADMAP.md) for the full design and phased plan.

## Status

Phase 0 — bootstrap. Package skeleton in place; primitives and orchestrator not yet implemented.

## Quickstart (developer)

```bash
# Sync env (uv-managed)
uv sync --extra dev

# Run all checks (the project gate)
uv run ruff check . && uv run mypy . && uv run pytest tests/ -v
```

## LLM setup (Phase 4+, not required for no-LLM runs)

The pipeline supports two LLM roles, both routed through LiteLLM:

- **Glue** (parameter-fill, classify) — small local model, default `Qwen3.5-9B-Q4_K_M.gguf` served by llama.cpp on `http://localhost:8080/v1`.
- **Narrative** — `deepseek/deepseek-chat` via DeepSeek's hosted API.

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

Setting `narrative.enabled: false` in a profile makes a run perform **zero LLM calls** end-to-end.

## CLI (planned)

```bash
digest run -p descriptive_overview --source data.csv
digest generate --source customers.csv --intent "find which segments drive revenue"
digest list
```

## Layout

See `ROADMAP.md` for the target repository layout.
