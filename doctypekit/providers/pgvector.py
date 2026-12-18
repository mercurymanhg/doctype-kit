"""Postgres with the pgvector extension.

Connection settings come from the standard PG* environment variables, or from the
variable named in `dsn_env`. Nothing secret goes in the config file.
"""
from __future__ import annotations

import json
import os
import re

from ..base import Store
from ..core import ProviderError, need
from ..registry import register


@register("store", "pgvector")
class PgVectorStore(Store):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.table = cfg.get("table", "doctypekit_chunks")
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", self.table):
            raise ProviderError("store.table must be a plain lowercase SQL identifier")
        self.psycopg = need("psycopg", "pgvector")
        self.ready = False

    def _connect(self):
        return self.psycopg.connect(os.environ.get(self.cfg.get("dsn_env", ""), ""))

    @staticmethod
    def _literal(vector) -> str:
        return "[" + ",".join(repr(float(v)) for v in vector) + "]"

    def add(self, records):
        if not records:
            return
        with self._connect() as conn:
            if not self.ready:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                conn.execute(
                    f"CREATE TABLE IF NOT EXISTS {self.table} (id text PRIMARY KEY, document text, "
                    f"doctype text, body text, meta jsonb, embedding vector({len(records[0]['vector'])}))")
                self.ready = True
            with conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO {self.table} (id, document, doctype, body, meta, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s::vector) ON CONFLICT (id) DO UPDATE SET "
                    "body = EXCLUDED.body, meta = EXCLUDED.meta, embedding = EXCLUDED.embedding, "
                    "doctype = EXCLUDED.doctype",
                    [(r["id"], r["document"], r["doctype"], r["text"], json.dumps(r["meta"]),
                      self._literal(r["vector"])) for r in records])

    def search(self, vector, k=5):
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id, document, doctype, body, 1 - (embedding <=> %s::vector) AS score "
                f"FROM {self.table} ORDER BY embedding <=> %s::vector LIMIT %s",
                (self._literal(vector), self._literal(vector), k)).fetchall()
        return [{"id": r[0], "document": r[1], "doctype": r[2], "text": r[3], "score": round(r[4], 4)}
                for r in rows]
