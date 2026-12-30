"""Tiny SQLite layer. JSON blobs keep the schema small and honest."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS shipments (id TEXT PRIMARY KEY, data TEXT NOT NULL, demo INTEGER NOT NULL DEFAULT 0,
  created TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS plots (id TEXT PRIMARY KEY, shipment_id TEXT NOT NULL, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS screens (plot_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS verdicts (plot_id TEXT PRIMARY KEY, data TEXT NOT NULL,
  created TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS evidence (id INTEGER PRIMARY KEY AUTOINCREMENT, plot_id TEXT NOT NULL, data TEXT NOT NULL,
  created TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS signoffs (plot_id TEXT PRIMARY KEY, data TEXT NOT NULL,
  created TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS usage (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, day TEXT NOT NULL,
  plot_id TEXT, purpose TEXT NOT NULL, model TEXT NOT NULL, mode TEXT NOT NULL,
  prompt_tokens INTEGER NOT NULL, cached_tokens INTEGER NOT NULL, completion_tokens INTEGER NOT NULL,
  cost_usd REAL NOT NULL, latency_ms INTEGER NOT NULL DEFAULT 0, request_id TEXT);
CREATE INDEX IF NOT EXISTS usage_day ON usage(day);
CREATE INDEX IF NOT EXISTS plots_ship ON plots(shipment_id);
"""


class DB:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    @contextmanager
    def tx(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, args))

    # --- helpers -----------------------------------------------------------
    def put(self, table: str, key_col: str, key: str, data: dict, **extra) -> None:
        cols = [key_col, "data", *extra.keys()]
        vals = [key, json.dumps(data), *extra.values()]
        ph = ",".join("?" for _ in cols)
        allowed = {"shipments", "plots", "screens", "verdicts", "signoffs"}
        if table not in allowed:
            raise ValueError("unknown table")
        with self.tx() as c:
            c.execute(f"INSERT OR REPLACE INTO {table} ({','.join(cols)}) VALUES ({ph})", vals)  # nosec B608

    def get(self, table: str, key_col: str, key: str) -> dict | None:
        allowed = {"shipments": "id", "plots": "id", "screens": "plot_id", "verdicts": "plot_id", "signoffs": "plot_id"}
        if allowed.get(table) != key_col:
            raise ValueError("unknown table")
        rows = self.q(f"SELECT data FROM {table} WHERE {key_col}=?", (key,))  # nosec B608
        return json.loads(rows[0]["data"]) if rows else None

    def add_evidence(self, plot_id: str, data: dict) -> int:
        with self.tx() as c:
            cur = c.execute("INSERT INTO evidence (plot_id, data) VALUES (?, ?)", (plot_id, json.dumps(data)))
            return int(cur.lastrowid)

    def evidence_for(self, plot_id: str) -> list[dict]:
        return [json.loads(r["data"]) | {"id": r["id"], "created": r["created"]}
                for r in self.q("SELECT id, data, created FROM evidence WHERE plot_id=? ORDER BY id", (plot_id,))]
