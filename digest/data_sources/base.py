"""DataSource ABC.

A `DataSource` exposes a deterministic `load()` returning a `pd.DataFrame`
and a `fingerprint()` returning a stable hash of the loaded data, used for
the `run_manifest.json` (AC-10).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class DataSource(ABC):
    """Abstract base for all data sources.

    Implementations must be deterministic: repeated `load()` calls with the
    same configured source must return DataFrames whose `fingerprint()`
    values are equal.
    """

    @abstractmethod
    def load(self) -> pd.DataFrame: ...

    @abstractmethod
    def fingerprint(self) -> str:
        """Stable identifier for the loaded data - used in run_manifest.json."""

    def column_labels(self) -> dict[str, str]:
        """Optional mapping from column name to a longer human-readable label.

        Used by sources that want to surface domain context the column
        headers do not capture (e.g. legacy CSVs whose first data row holds
        question text). Default is an empty dict; sources opt in.
        """
        return {}


def hash_dataframe(df: pd.DataFrame) -> str:
    """Hash a DataFrame's content + column order in a stable way.

    Used by file-based DataSources after loading so the same on-disk content
    yields the same fingerprint regardless of platform.
    """
    import hashlib

    import numpy as np

    h = hashlib.sha256()
    h.update("|".join(df.columns.astype(str)).encode())
    h.update(b"\x00")
    h.update("|".join(str(t) for t in df.dtypes).encode())
    h.update(b"\x00")
    row_hashes = np.asarray(pd.util.hash_pandas_object(df, index=True).to_numpy())
    h.update(row_hashes.tobytes())
    return h.hexdigest()
