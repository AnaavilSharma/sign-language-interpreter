"""SQLite storage: users, feedback, recording consent. Landmarks themselves live in npz files."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  username TEXT PRIMARY KEY, pw_hash TEXT NOT NULL, role TEXT NOT NULL CHECK (role IN
  ('admin', 'recorder')));
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY, ts REAL, lang TEXT, predicted TEXT, correct TEXT, top3 TEXT);
CREATE TABLE IF NOT EXISTS consent (
  id INTEGER PRIMARY KEY, ts REAL, signer_id TEXT, lang TEXT, recorded_by TEXT,
  statement TEXT, withdrawn REAL);
CREATE TABLE IF NOT EXISTS recordings (
  id INTEGER PRIMARY KEY, ts REAL, signer_id TEXT, lang TEXT, gloss TEXT, path TEXT);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def now() -> float:
    return time.time()
