"""A board saved in a SQLite file, so it survives restarts. Standard library only.

The board itself stays in memory; every change is written to the file as it happens
(one transaction per change), and Board.open(path) loads it again. One process owns a
board file at a time: the file is locked while it is open, so a second process cannot
silently work on a diverging copy. Agents in other processes reach the board through
that process, e.g. the MCP server.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, n INTEGER NOT NULL, state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS thresholds (agent TEXT PRIMARY KEY, state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS history (seq INTEGER PRIMARY KEY, event TEXT NOT NULL);
"""
FORMAT = 1


class StoreError(Exception):
    """The board file cannot be used (held by another process, or of an unknown format)."""


class SQLiteStore:
    def __init__(self, path: str):
        self.path = path
        self.db = sqlite3.connect(path, timeout=0.1, isolation_level=None, check_same_thread=False)
        try:
            self.db.execute("PRAGMA locking_mode = EXCLUSIVE")
            self.db.execute("PRAGMA journal_mode = WAL")
            self.db.execute("PRAGMA synchronous = NORMAL")
            self.db.execute("BEGIN IMMEDIATE")  # takes the lock now, and keeps it (exclusive mode)
            self.db.executescript(SCHEMA)  # also commits
        except sqlite3.OperationalError as e:
            self.db.close()
            if "locked" in str(e):
                raise StoreError(f"{path} is open in another process; one process owns a board file at a time") from None
            raise
        found = self._meta("format")
        if found is None:
            self.db.execute("INSERT INTO meta VALUES ('format', ?)", (str(FORMAT),))
        elif int(found) != FORMAT:
            raise StoreError(f"{path} has board format {found}; this version of hiveboard reads format {FORMAT}")

    def _meta(self, name: str) -> Optional[str]:
        row = self.db.execute("SELECT value FROM meta WHERE name = ?", (name,)).fetchone()
        return row[0] if row else None

    # ---------------------------------------------------------------- reading

    def load(self) -> Optional[dict]:
        """The saved board, or None for a new file."""
        if self._meta("now") is None:
            return None
        return {
            "config": json.loads(self._meta("config") or "{}"),
            "now": float(self._meta("now")),
            "next_id": int(self._meta("next_id")),
            "tasks": [json.loads(r[0]) for r in self.db.execute("SELECT state FROM tasks ORDER BY n")],
            "thresholds": {a: json.loads(s) for a, s in self.db.execute("SELECT agent, state FROM thresholds")},
            "history": [json.loads(r[0]) for r in self.db.execute("SELECT event FROM history ORDER BY seq")],
        }

    # ---------------------------------------------------------------- writing

    def save_config(self, config: Any) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('config', ?)", (json.dumps(asdict(config)),))

    def save(self, now: float, next_id: int, task: Optional[dict], thresholds: dict[str, dict], event: Optional[dict]) -> None:
        """One change: the task it touched, the agents whose thresholds moved, and its history event."""
        with self.db:
            self.db.execute("BEGIN")
            self.db.executemany(
                "INSERT OR REPLACE INTO meta VALUES (?, ?)", (("now", repr(now)), ("next_id", str(next_id)))
            )
            if task is not None:
                self.db.execute(
                    "INSERT OR REPLACE INTO tasks VALUES (?, ?, ?)", (task["id"], int(task["id"][1:]), json.dumps(task))
                )
            self.db.executemany(
                "INSERT OR REPLACE INTO thresholds VALUES (?, ?)", ((a, json.dumps(t)) for a, t in thresholds.items())
            )
            if event is not None:
                self.db.execute("INSERT INTO history VALUES (?, ?)", (event["seq"], json.dumps(event)))

    def close(self) -> None:
        self.db.close()
