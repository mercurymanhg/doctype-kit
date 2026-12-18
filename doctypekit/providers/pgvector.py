"""Postgres with the pgvector extension.

Connection settings come from the standard PG* environment variables, or from the
variable named in `dsn_env`. Nothing secret goes in the config file.

The first write runs CREATE EXTENSION IF NOT EXISTS vector. Have a database admin create
the extension once, so the application role needs no more than its own table.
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
        if not self.ready:
            with self._connect() as conn:  # own transaction: a failed insert must not undo it
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                conn.execute(
                    f"CREATE TABLE IF NOT EXISTS {self.table} (id text PRIMARY KEY, document text, "
                    f"doctype text, body text, meta jsonb, embedding vector({len(records[0]['vector'])}))")
            self.ready = True
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.table} WHERE document = ANY(%s)",
                        (sorted({r["document"] for r in records}),))
            cur.executemany(
                f"INSERT INTO {self.table} (id, document, doctype, body, meta, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s::vector)",
                [(r["id"], r["document"], r["doctype"], r["text"].replace("\x00", ""),
                  json.dumps(r["meta"]), self._literal(r["vector"])) for r in records])

    def search(self, vector, k=5):
        try:
            rows = self._rows(vector, k)
        except self.psycopg.errors.UndefinedTable:  # nothing has been indexed yet
            return []
        return [{"id": r[0], "document": r[1], "doctype": r[2], "text": r[3], "score": round(r[4], 4)}
                for r in rows]

    def _rows(self, vector, k):
        with self._connect() as conn:
            return conn.execute(
                f"SELECT id, document, doctype, body, 1 - (embedding <=> %s::vector) AS score "
                f"FROM {self.table} ORDER BY embedding <=> %s::vector LIMIT %s",
                (self._literal(vector), self._literal(vector), k)).fetchall()
