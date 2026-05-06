"""Parquet file DataSource."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from digest.data_sources.base import DataSource


@dataclass(frozen=True)
class ParquetSource(DataSource):
    path: Path

    def load(self) -> pd.DataFrame:
        return pd.read_parquet(self.path)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(b"parquet:")
        h.update(str(self.path).encode())
        h.update(b"\x00")
        with open(self.path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
