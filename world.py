"""The outside world: a tiny ticket system and service controller.

It lives in its own SQLite database, separate from LangGraph's checkpoints. That is
the point: a checkpoint can record what a node returned, not what it did out here.
"""

import sqlite3
import threading


class World:
    def __init__(self, timeout_after_first_ticket: bool = False):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.executescript(
            """
            CREATE TABLE tickets  (id INTEGER PRIMARY KEY, title   TEXT, idem_key TEXT UNIQUE);
            CREATE TABLE restarts (id INTEGER PRIMARY KEY, service TEXT, idem_key TEXT UNIQUE);
            """
        )
        self._lock = threading.Lock()  # ToolNode runs tools in a thread pool
        self._timeout_pending = timeout_after_first_ticket

    def _insert(self, table: str, column: str, value: str, key: str | None) -> int:
        # One transaction: the key and the effect commit together or not at all.
        with self._lock, self.db:
            row = self.db.execute(
                f"INSERT INTO {table} ({column}, idem_key) VALUES (?, ?) "
                "ON CONFLICT (idem_key) DO NOTHING RETURNING id",
                (value, key),
            ).fetchone()
            if row is None:  # this key already ran, so hand back the original result
                row = self.db.execute(
                    f"SELECT id FROM {table} WHERE idem_key = ?", (key,)
                ).fetchone()
        return row[0]

    def create_ticket(self, title: str, key: str | None = None) -> str:
        ticket_id = self._insert("tickets", "title", title, key)
        if self._timeout_pending:
            # The ticket is committed, but the caller never hears back.
            self._timeout_pending = False
            raise TimeoutError("ticket API timed out after committing")
        return f"ticket #{ticket_id} created"

    def restart_service(self, service: str, key: str | None = None) -> str:
        self._insert("restarts", "service", service, key)
        return f"{service} restarted"

    def count(self, table: str) -> int:
        return self.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
