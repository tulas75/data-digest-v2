# AC-4 verification — small-LLM live run

This doc closes the live-model gates from `ROADMAP.md` against the locked v1 targets:

| AC  | Claim |
|-----|-------|
| AC-2 | Total tokens for a typical 4–5 sub-task profile run: ≤ 4K input + ≤ 2K output (with narrative enabled). |
| AC-3 | No single LLM prompt exceeds 1.5K tokens. |
| AC-4 | All glue LLM calls succeed on `Qwen3.5-9B-Q4_K_M.gguf` (or comparable 7–13B). |
| AC-8 | Profile generator produces a valid runnable `ProfileSpec` in ≤ 30 s wall time and ≤ 2 LLM calls. |

The hermetic test suite covers AC-1, AC-3 (static budget assertions), AC-6, AC-7, AC-9, AC-10. AC-2/AC-4/AC-8 require a real small model, so they live in `tests/integration/test_live_llm.py` and are gated on `DIGEST_LIVE_LLM=1`.

## Procedure

### 1. Get the model

```bash
# Any 7–13B GGUF works; the locked default is Qwen3.5-9B-Q4_K_M.
huggingface-cli download Qwen/Qwen3.5-9B-Instruct-GGUF \
    Qwen3.5-9B-Q4_K_M.gguf --local-dir ~/models
```

(Adjust the repo id if upstream renames; the only requirement is OpenAI-compatible chat-completions JSON-mode reliability.)

### 2. Start `llama-server`

```bash
llama-server \
    -m ~/models/Qwen3.5-9B-Q4_K_M.gguf \
    --port 8080 --host 0.0.0.0 \
    -c 8192
```

Leave it running in a second terminal.

### 3. Configure environment

```bash
export DIGEST_LIVE_LLM=1
export OPENAI_API_BASE=http://localhost:8080/v1
export OPENAI_API_KEY=sk-no-key            # placeholder; llama.cpp ignores it
export DEEPSEEK_API_KEY=sk-...             # real key for the narrative model
```

### 4. Run the live tests

```bash
uv run pytest tests/integration/test_live_llm.py -v -s
```

The `-s` is important — the tests print per-call token counts and the rendered narrative.

Expected: the 6 currently-skipped tests all pass.

| Test | Closes |
|------|--------|
| `test_live_glue_complete_structured` | AC-4 (glue JSON parses on Qwen3.5-9B) |
| `test_live_glue_classify` | AC-4 |
| `test_live_narrative_returns_paragraphs` | AC-4 (narrative end-to-end) |
| `test_live_narrative_prompt_within_budget` | AC-3 (asserts < 1500 input tokens) |
| `test_live_full_run_with_narrative` | AC-2 (end-to-end run with narrative) |
| `test_live_generator` | AC-8 (asserts ≤ 30 s wall time) |

### 5. Inspect a real-run manifest for AC-2

`test_live_full_run_with_narrative` writes a complete run to a tmp dir. To capture a permanent artefact for AC-2 evidence:

```bash
uv run digest run descriptive_overview \
    --source examples/data/your_sample.csv \
    --with-narrative \
    --out runs/ac4_manifest_evidence
```

Then check the manifest:

```bash
jq '{token_usage: .token_usage // "n/a", llm_calls: .llm_calls // "n/a"}' \
    runs/ac4_manifest_evidence/run_manifest.json
```

(If your manifest doesn't currently emit token totals, capture them from `pytest -s` output — the live tests print the per-call counts.)

AC-2 passes when the sum of all input tokens across the run ≤ 4096 and output tokens ≤ 2048.

### 6. Record results

Append (or create) `docs/ac4_results.md` with one block per verification run:

```markdown
## YYYY-MM-DD

- glue model: Qwen3.5-9B-Q4_K_M.gguf
- narrative model: deepseek/deepseek-chat
- profile: descriptive_overview (3 sub-tasks)
- input tokens: <X>     (AC-2: ≤ 4096)
- output tokens: <Y>    (AC-2: ≤ 2048)
- max single prompt:    (AC-3: ≤ 1500)
- glue parse failures: 0 / N  (AC-4)
- generator wall time: <Z>s   (AC-8: ≤ 30)
- pytest output: PASS / FAIL
```

A passing block closes AC-2, AC-3, AC-4, and AC-8 against the locked v1 targets. Re-run on every model upgrade (e.g. switching the glue model) to confirm budgets still hold.

## Troubleshooting

- **`llama-server` returns non-JSON for structured calls.** The retry path in `digest/llm/glue.py` retries once on validation failure with a corrective hint, then raises. If it raises consistently, lower `temperature` (LiteLLM kwarg) or pick a stronger 7–13B model (Qwen 14B, Llama-3.1-8B-Instruct).
- **Narrative call rate-limited.** DeepSeek throttles aggressively on free-tier keys. Re-run; the narrative is a single call so retries are cheap.
- **AC-3 fails.** Inspect the system prompt in `digest/llm/narrative.py` `_build_prompt` and the glue prompts in `digest/llm/glue.py`. The static `tests/unit/test_narrative.py::test_narrative_prompt_within_budget` test catches regressions before they hit live.
