"""Typer CLI entrypoint. Phase 6 fills in the actual commands."""

from __future__ import annotations

import typer

app = typer.Typer(
    name="digest",
    help="data-digest-v2 — declarative, reproducible data analysis profiles.",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print the package version."""
    from digest import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
