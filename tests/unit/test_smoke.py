"""Phase-0 smoke test: verify the package imports and exposes a version."""

from __future__ import annotations

from digest import __version__


def test_package_version_is_string() -> None:
    assert isinstance(__version__, str)
    assert __version__ != ""
