"""run_manifest.json writer (AC-10).

The manifest is the single source of truth for verifying a rerun is
identical to a previous run. It contains: a hash of the profile spec, a
fingerprint of the input data, the seed, dependency versions, the task
execution order, per-task findings hashes, and a combined findings hash.

The manifest deliberately contains **no timestamp** — that would make
byte-equality between reruns impossible. The output directory name carries
the timestamp.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from digest.orchestrator import RunResults
    from digest.spec import ProfileSpec

_TRACKED_PACKAGES = (
    "pandas",
    "scikit-learn",
    "scipy",
    "statsmodels",
    "matplotlib",
    "pydantic",
    "numpy",
)


def _hash_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _spec_hash(spec: ProfileSpec) -> str:
    canonical = spec.model_dump(mode="json")
    return _hash_str(json.dumps(canonical, sort_keys=True, ensure_ascii=False))


def _findings_hashes(results: RunResults) -> dict[str, str]:
    return {tid: _hash_str(o.findings.model_dump_json()) for tid, o in results.items()}


def _is_deterministic(results: RunResults) -> bool:
    """A run is deterministic only if every task says so. Primitives that call
    LLMs at runtime (e.g. ``sentiment_classify``) carry ``deterministic=False``
    on their findings; the manifest aggregates them here so consumers can tell
    at a glance whether a rerun would be byte-identical."""
    for output in results.values():
        dump = output.findings.model_dump(mode="json")
        if dump.get("deterministic") is False:
            return False
    return True


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "unknown"
    return versions


def write_manifest(
    spec: ProfileSpec,
    results: RunResults,
    source_fingerprint: str,
    output_dir: Path,
) -> Path:
    """Write `{output_dir}/run_manifest.json` and return its path."""
    findings_hashes = _findings_hashes(results)
    task_order = list(results.keys())
    combined = _hash_str("".join(findings_hashes[tid] for tid in task_order))

    manifest = {
        "profile_name": spec.name,
        "profile_spec_hash": _spec_hash(spec),
        "source_hash": source_fingerprint,
        "seed": spec.seed,
        "deterministic": _is_deterministic(results),
        "python_version": platform.python_version(),
        "implementation": sys.implementation.name,
        "package_versions": _package_versions(),
        "task_order": task_order,
        "findings_hashes": findings_hashes,
        "combined_findings_hash": combined,
    }
    path = output_dir / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
    return path
