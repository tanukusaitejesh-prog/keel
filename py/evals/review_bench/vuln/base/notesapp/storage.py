"""SQLite storage for notes."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass
class Note:
    id: int
    title: str


def connect(path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY, title TEXT NOT NULL, created REAL NOT NULL)")
    return conn


def add_note(conn: sqlite3.Connection, title: str, created: float) -> int:
    cur = conn.execute("INSERT INTO notes (title, created) VALUES (?, ?)", (title, created))
    return int(cur.lastrowid)


def search_notes(conn: sqlite3.Connection, term: str, limit: int = 20) -> list[Note]:
    """Notes whose title contains `term` (a search box value typed by the user), newest first."""
    rows = conn.execute(
        "SELECT id, title FROM notes WHERE title LIKE ? ORDER BY created DESC LIMIT ?",
        (f"%{term}%", limit),
    ).fetchall()
    return [Note(*row) for row in rows]
