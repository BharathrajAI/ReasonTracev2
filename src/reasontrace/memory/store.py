"""SQLite persistent memory with timestamps and supersession links."""
from __future__ import annotations
import sqlite3
import time
from pathlib import Path
from ..schemas import Memory


class MemoryStore:
    def __init__(self, path: str = "data/memories.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("""CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY, text TEXT NOT NULL,
            created_at REAL NOT NULL, supersedes TEXT)""")
        self.db.commit()

    def add(self, text: str, *, id: str | None = None,
            supersedes: str | None = None, created_at: float | None = None) -> Memory:
        mid = id or f"m{self.db.execute('SELECT COUNT(*) FROM memories').fetchone()[0] + 1}"
        ts = time.time() if created_at is None else created_at
        self.db.execute("INSERT INTO memories VALUES (?,?,?,?)", (mid, text, ts, supersedes))
        self.db.commit()
        return Memory(mid, text, ts, supersedes)

    def all(self) -> list[Memory]:
        rows = self.db.execute(
            "SELECT id,text,created_at,supersedes FROM memories ORDER BY created_at").fetchall()
        return [Memory(*r) for r in rows]
