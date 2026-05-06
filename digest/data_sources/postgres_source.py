"""Postgres DataSource — explicit, parameterized queries only.

The query is supplied verbatim from the profile spec; LLM-generated SQL is
not allowed at runtime. Parameters use psycopg's `%(name)s` named
placeholders so injection is impossible regardless of param values.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import psycopg

from digest.data_sources.base import DataSource


@dataclass(frozen=True)
class PostgresSource(DataSource):
    dsn: str
    query: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("PostgresSource: query must be a non-empty string")

    def load(self) -> pd.DataFrame:
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute(self.query, self.params)
            rows = cur.fetchall()
            columns = [c[0] for c in (cur.description or [])]
        return pd.DataFrame(rows, columns=columns)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(b"postgres:")
        h.update(self.query.strip().encode())
        h.update(b"\x00")
        h.update(json.dumps(self.params, sort_keys=True, default=str).encode())
        return h.hexdigest()
