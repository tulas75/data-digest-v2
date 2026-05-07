"""CSV file DataSource.

Optionally treats one row inside the CSV as a column-label row (legacy
surveys often store question text on the first data row, after the header
of short identifiers like ``q4``). When ``header_label_row`` is set, that
row is parsed once for labels then dropped from the loaded DataFrame, so
downstream primitives never see it as data.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from digest.data_sources.base import DataSource


@dataclass(frozen=True)
class CsvSource(DataSource):
    path: Path
    header_label_row: int | None = None

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.path)
        if self.header_label_row is not None and 0 <= self.header_label_row < len(df):
            df = df.drop(df.index[self.header_label_row]).reset_index(drop=True)
        return df

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(b"csv:")
        h.update(str(self.path).encode())
        if self.header_label_row is not None:
            h.update(f"|label_row={self.header_label_row}".encode())
        h.update(b"\x00")
        with open(self.path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def column_labels(self) -> dict[str, str]:
        if self.header_label_row is None:
            return {}
        sub = pd.read_csv(self.path, nrows=self.header_label_row + 1)
        if self.header_label_row >= len(sub):
            return {}
        label_row = sub.iloc[self.header_label_row]
        out: dict[str, str] = {}
        for col in sub.columns:
            value = label_row[col]
            if pd.isna(value):
                continue
            text = str(value).strip()
            # Skip cells whose value just repeats the column name (those carry
            # no extra information), and skip empties.
            if not text or text == str(col):
                continue
            out[str(col)] = text
        return out
