"""Локальная SQLite-база: лимиты, настройки, личные ключи ElevenLabs."""
from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

_path: Path | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id  INTEGER PRIMARY KEY,
    username TEXT,
    eleven_key TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS settings_kv (
    user_id INTEGER NOT NULL,
    key     TEXT NOT NULL,
    value   TEXT NOT NULL,
    PRIMARY KEY (user_id, key)
);
CREATE TABLE IF NOT EXISTS usage (
    day    TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    count  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, user_id)
);
CREATE TABLE IF NOT EXISTS global_usage (
    day   TEXT PRIMARY KEY,
    count INTEGER NOT NULL DEFAULT 0
);
"""


def init(path: Path) -> None:
    global _path
    _path = Path(path)
    _path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(_path) as con:
        con.executescript(SCHEMA)


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(_path, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def ensure_user(user_id: int, username: str | None = None) -> None:
    assert _path is not None
    with _connect() as con:
        con.execute(
            "INSERT OR IGNORE INTO users (user_id, username) VALUES (?, ?)",
            (user_id, username),
        )
        if username:
            con.execute("UPDATE users SET username = ? WHERE user_id = ?", (username, user_id))


def get_user_key(user_id: int) -> str | None:
    with _connect() as con:
        row = con.execute("SELECT eleven_key FROM users WHERE user_id = ?", (user_id,)).fetchone()
    return row["eleven_key"] if row and row["eleven_key"] else None


def set_user_key(user_id: int, key: str | None, username: str | None = None) -> None:
    ensure_user(user_id, username)
    with _connect() as con:
        con.execute("UPDATE users SET eleven_key = ? WHERE user_id = ?", (key, user_id))


def get_setting(user_id: int, key: str, default: str | None = None) -> str | None:
    with _connect() as con:
        row = con.execute(
            "SELECT value FROM settings_kv WHERE user_id = ? AND key = ?",
            (user_id, key),
        ).fetchone()
    return row["value"] if row else default


def set_setting(user_id: int, key: str, value: str) -> None:
    with _connect() as con:
        con.execute(
            "INSERT INTO settings_kv (user_id, key, value) VALUES (?, ?, ?) "
            "ON CONFLICT(user_id, key) DO UPDATE SET value = excluded.value",
            (user_id, key, value),
        )


def get_user_used(day: str, user_id: int) -> int:
    with _connect() as con:
        row = con.execute(
            "SELECT count FROM usage WHERE day = ? AND user_id = ?", (day, user_id)
        ).fetchone()
    return row["count"] if row else 0


def inc_user_used(day: str, user_id: int, delta: int) -> None:
    with _connect() as con:
        con.execute(
            "INSERT INTO usage (day, user_id, count) VALUES (?, ?, ?) "
            "ON CONFLICT(day, user_id) DO UPDATE SET count = count + excluded.count",
            (day, user_id, delta),
        )


def get_global_used(day: str) -> int:
    with _connect() as con:
        row = con.execute("SELECT count FROM global_usage WHERE day = ?", (day,)).fetchone()
    return row["count"] if row else 0


def inc_global_used(day: str, delta: int) -> None:
    with _connect() as con:
        con.execute(
            "INSERT INTO global_usage (day, count) VALUES (?, ?) "
            "ON CONFLICT(day) DO UPDATE SET count = count + excluded.count",
            (day, delta),
        )


def today() -> str:
    return date.today().isoformat()
