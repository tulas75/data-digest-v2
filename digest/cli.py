"""Typer CLI for `digest run`, `digest generate`, `digest list`, `digest version`."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer
import yaml

from digest import profile_catalog
from digest.data_sources.base import DataSource
from digest.data_sources.csv_source import CsvSource
from digest.data_sources.parquet_source import ParquetSource
from digest.generator import generate_profile_yaml
from digest.orchestrator import run_profile
from digest.spec import ProfileSpec

app = typer.Typer(
    name="digest",
    help="data-digest-v2 — declarative, reproducible data analysis profiles.",
    no_args_is_help=True,
)


# ---------- helpers ----------


def _load_spec_dict(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise typer.BadParameter(f"profile YAML must be a mapping: {path}")
    return data


def _apply_source_override(data: dict[str, Any], source: Path) -> None:
    """Swap the data_source path while preserving same-type options.

    When the override matches the spec's existing source type (e.g. CSV
    overriding CSV), keep extras like ``header_label_row`` so they don't
    silently disappear and turn a numeric column into strings at load.
    A type switch (CSV -> Parquet) replaces the block wholesale.
    """
    ext = source.suffix.lower()
    if ext == ".csv":
        new_type = "csv"
    elif ext == ".parquet":
        new_type = "parquet"
    else:
        raise typer.BadParameter(
            f"unsupported --source extension {ext!r}; expected .csv or .parquet"
        )
    existing = data.get("data_source")
    if isinstance(existing, dict) and existing.get("type") == new_type:
        merged = dict(existing)
        merged["path"] = str(source)
        data["data_source"] = merged
    else:
        data["data_source"] = {"type": new_type, "path": str(source)}


def _apply_narrative_override(
    data: dict[str, Any], no_narrative: bool, with_narrative: bool
) -> None:
    if no_narrative and with_narrative:
        raise typer.BadParameter(
            "--no-narrative and --with-narrative are mutually exclusive"
        )
    if not (no_narrative or with_narrative):
        return
    narrative = data.setdefault("narrative", {})
    if not isinstance(narrative, dict):
        raise typer.BadParameter("profile `narrative` block must be a mapping")
    narrative["enabled"] = with_narrative


def _default_out_dir() -> Path:
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    return Path("runs") / ts


def _source_from_path(path: Path) -> DataSource:
    ext = path.suffix.lower()
    if ext == ".csv":
        return CsvSource(path=path)
    if ext == ".parquet":
        return ParquetSource(path=path)
    raise typer.BadParameter(
        f"unsupported --source extension {ext!r}; expected .csv or .parquet"
    )


# ---------- commands ----------


@app.command()
def version() -> None:
    """Print the package version."""
    from digest import __version__

    typer.echo(__version__)


@app.command(name="list")
def list_command() -> None:
    """List shipped example profiles."""
    profiles = profile_catalog.list_shipped()
    if not profiles:
        typer.echo("(no shipped profiles)")
        return
    width = max(len(p.name) for p in profiles)
    for p in profiles:
        typer.echo(f"{p.name.ljust(width)}  {p.description}")


@app.command(name="run")
def run_command(
    profile: str = typer.Argument(
        ...,
        help="Profile name (shipped) or path to a YAML file.",
    ),
    source: Path | None = typer.Option(
        None,
        "--source",
        "-s",
        help="Override the profile's data_source with this CSV/Parquet path.",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Output directory. Default: runs/<UTC-timestamp>/",
    ),
    no_narrative: bool = typer.Option(
        False,
        "--no-narrative",
        help="Force narrative.enabled=false (zero LLM calls).",
    ),
    with_narrative: bool = typer.Option(
        False,
        "--with-narrative",
        help="Force narrative.enabled=true.",
    ),
) -> None:
    """Run a profile end-to-end: findings, charts, manifest, and HTML report."""
    profile_path = profile_catalog.resolve(profile)
    data = _load_spec_dict(profile_path)

    if source is not None:
        _apply_source_override(data, source)
    _apply_narrative_override(data, no_narrative, with_narrative)

    spec = ProfileSpec.model_validate(data)
    output_dir = out or _default_out_dir()

    typer.echo(f"running {spec.name!r} -> {output_dir}")
    run_profile(spec, output_dir)
    typer.echo(f"report: {output_dir / 'report.html'}")


@app.command(name="generate")
def generate_command(
    source: Path = typer.Option(
        ...,
        "--source",
        "-s",
        exists=True,
        help="CSV or Parquet file to analyze.",
    ),
    intent: str | None = typer.Option(
        None,
        "--intent",
        help="Optional free-text description of what you want from the analysis.",
    ),
    out: Path = typer.Option(
        Path("profile.yaml"),
        "--out",
        "-o",
        help="Where to write the generated YAML.",
    ),
    name: str | None = typer.Option(
        None,
        "--name",
        help="Override the generated profile's `name` field.",
    ),
) -> None:
    """Generate an editable profile YAML from a dataset (uses the glue LLM)."""
    src = _source_from_path(source)
    typer.echo(f"profiling {source} ...")
    path = generate_profile_yaml(src, out, intent=intent, name=name)
    typer.echo(f"wrote {path}")


if __name__ == "__main__":
    app()
