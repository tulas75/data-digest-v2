# Test-Driven Development (TDD)

This project follows TDD practices. When implementing features or fixing bugs:

## The Red-Green-Refactor Cycle

1. **RED**: Write a failing test first
   - Create test in appropriate location (`tests/unit/` or `tests/integration/`)
   - Run the test to confirm it fails
   - The test should fail for the right reason (not syntax errors)

2. **GREEN**: Write minimal code to pass the test
   - Implement just enough to make the test pass
   - Don't over-engineer or add unrequested features
   - Run tests to confirm they pass

3. **REFACTOR**: Clean up while keeping tests green
   - Improve code quality without changing behavior
   - Run tests after each refactor step

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/unit/primitives/test_descriptive.py -v

# Run with coverage
pytest tests/ --cov=digest --cov-report=html
```

## Testing LLM Outputs

LLM outputs are non-deterministic. Follow these strategies:

| What to Test | How to Test |
|--------------|-------------|
| JSON structure | Validate Pydantic schema, required fields |
| Output format | Check type, length constraints |
| Key concepts | Use `assert_contains_concepts()` helper |
| Error handling | Mock failures, verify graceful handling |

**DO NOT** test exact LLM text output — it varies between runs.

## Writing Tests

1. **Location**:
   - Unit tests → `tests/unit/`
   - Integration tests → `tests/integration/`

2. **Naming**: `test_<function>_<scenario>()`

3. **Structure** (Arrange-Act-Assert):
   ```python
   def test_function_does_something():
       # Arrange
       input_data = create_test_data()

       # Act
       result = function_under_test(input_data)

       # Assert
       assert result.status == "SUCCESS"
   ```

4. **Mocking**: Use fixtures from `conftest.py`:
   - `mock_llm` — Mock LLM responses (returns Pydantic-valid objects)
   - `sample_dataframe` — Test data
   - `tmp_output_dir` — Temporary directories

## Determinism rule (project-specific)

This project's primary goal is reproducibility. Tests for primitives MUST verify that running a primitive twice on the same input with the same seed produces byte-identical findings. Add a determinism assertion (`hash(findings.model_dump_json())`) in every primitive test.

## Before Submitting Code

Always run:
```bash
ruff check . && mypy . && pytest tests/ -v --tb=short
```

All checks must pass before implementation is complete.

# Linting

This project uses Ruff for linting/formatting and Mypy for type checking.

## Running Linters

```bash
# Check for lint errors
ruff check .

# Auto-fix lint errors
ruff check . --fix

# Format code
ruff format .

# Type check
mypy .
```
