"""Profile catalog — discover shipped templates and resolve user-supplied
profile arguments to filesystem paths.

`digest run` accepts either:
- a name (e.g. `descriptive_overview`) → looked up in `digest.profiles`
- a path (e.g. `./my_profile.yaml`) → used directly

Shipped profiles live inside the `digest.profiles` package so they ship in
the wheel and are accessible regardless of the user's CWD.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ShippedProfile:
    name: str
    path: Path
    description: str


def _shipped_files() -> list[Path]:
    package = resources.files("digest.profiles")
    paths: list[Path] = []
    for entry in package.iterdir():
        name = entry.name
        if name.endswith(".yaml") and not name.startswith("_"):
            paths.append(Path(str(entry)))
    return sorted(paths)


def list_shipped() -> list[ShippedProfile]:
    """Return all shipped profile templates with their `description` field."""
    out: list[ShippedProfile] = []
    for path in _shipped_files():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        out.append(
            ShippedProfile(
                name=str(data.get("name", path.stem)),
                path=path,
                description=str(data.get("description", "")).strip(),
            )
        )
    return out


def resolve(arg: str) -> Path:
    """Resolve a profile argument to a filesystem path.

    If `arg` looks like a path (contains a path separator or ends in `.yaml`)
    it is treated as a literal path. Otherwise we look it up by name among
    shipped profiles. Raises `FileNotFoundError` if neither resolves.
    """
    candidate = Path(arg)
    looks_like_path = (
        "/" in arg
        or "\\" in arg
        or candidate.suffix in (".yaml", ".yml")
    )
    if looks_like_path:
        if not candidate.exists():
            raise FileNotFoundError(f"profile file not found: {arg}")
        return candidate

    for shipped in list_shipped():
        if shipped.name == arg or shipped.path.stem == arg:
            return shipped.path

    available = ", ".join(p.name for p in list_shipped())
    raise FileNotFoundError(
        f"profile {arg!r} is not a shipped profile and not a path. "
        f"Available shipped profiles: {available}"
    )
