#!/usr/bin/env python3
# Copied unchanged from ~/aidyn/Astro_dog/vision/face_gallery.py (Astro_dog commit 26177d3).
"""Face-identity gallery: name -> ArcFace embedding(s), with cosine matching.

This is the vision-side counterpart to voice_commander/robot.db. Voice learns a
name by ear; this file learns a face by sight and binds that face to the SAME
canonical name the voice store uses. On the robot the two are synced (a name
learned by voice can be enrolled here, and a name matched here can be spoken).

Design choices (see vision/PLAN.md):
  - SEPARATE SQLite DB (vision/face_gallery.db) for now. Keeps vision state out
    of the running brain's DB; it can be merged/synced later without a schema
    migration on the robot. The `canonical` column is the join key to robot.db.
  - Embeddings stored as raw float32 blobs, matched with numpy cosine. No
    sqlite-vec / FAISS dependency: galleries are tiny (a handful of people), so
    a brute-force dot product is faster than any index and far less to install.
  - MULTIPLE embeddings per person are supported (several angles/lightings).
    Matching takes the best (max) similarity across all of a person's vectors,
    which is more robust than averaging and needs no recalibration on re-enroll.

The matching math is deliberately in pure functions so it can be unit-tested
without a DB, a camera, or a model:

    cosine(a, b)            -> float
    best_match(query, gallery, threshold) -> (name|None, score)

Usage (as a library; the CLIs import it):
    g = Gallery("vision/face_gallery.db")
    g.enroll("sherwin", emb)                 # emb: np.ndarray[512], L2-normalised
    name, score = g.identify(emb, threshold=0.4)
"""
from __future__ import annotations

import os
import sqlite3
import time

import numpy as np

# Same threshold family as ArcFace convention: same-person cosine is typically
# >= ~0.4, different-person < ~0.3. Tunable at every call site.
DEFAULT_THRESHOLD = 0.4

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS faces(
  id INTEGER PRIMARY KEY,
  canonical TEXT NOT NULL,
  display TEXT,
  embedding BLOB NOT NULL,
  first_seen INTEGER,
  last_seen INTEGER
);
CREATE INDEX IF NOT EXISTS faces_canonical ON faces(canonical);
"""


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors. Does not assume either is normalised."""
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def best_match(query: np.ndarray, gallery: list[tuple[str, np.ndarray]],
               threshold: float) -> tuple[str | None, float]:
    """Return (name, score) for the best gallery entry over `threshold`, else (None, best_score).

    Pure: no DB, no model. `gallery` is [(canonical, embedding), ...]. The best
    score is returned even when below threshold so the caller can log "closest
    was X at 0.31" — the single most useful line when tuning a threshold.
    """
    best_name, best_score = None, -1.0
    for name, emb in gallery:
        s = cosine(query, emb)
        if s > best_score:
            best_name, best_score = name, s
    if best_score >= threshold:
        return best_name, best_score
    return None, best_score


class Gallery:
    """SQLite-backed face gallery. Thread-safe enough for one writer process."""

    def __init__(self, path: str = "vision/face_gallery.db"):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self):
        self.db.close()

    # --- writes -----------------------------------------------------------
    def enroll(self, canonical: str, embedding: np.ndarray,
               display: str | None = None) -> int:
        """Add one embedding for `canonical` (multiple calls = multiple views).

        Returns the new row id. `canonical` is lowercased to match the voice
        store's convention (robot.db users.canonical).
        """
        canonical = canonical.strip().lower()
        if not canonical:
            raise ValueError("empty canonical name")
        emb = np.asarray(embedding, dtype=np.float32).ravel()
        now = int(time.time())
        cur = self.db.execute(
            "INSERT INTO faces(canonical, display, embedding, first_seen, last_seen)"
            " VALUES(?,?,?,?,?)",
            (canonical, display or canonical.capitalize(), emb.tobytes(), now, now),
        )
        self.db.commit()
        return int(cur.lastrowid)

    def forget(self, canonical: str) -> int:
        """Delete every embedding for a name. Returns rows removed."""
        cur = self.db.execute("DELETE FROM faces WHERE canonical=?", (canonical.strip().lower(),))
        self.db.commit()
        return cur.rowcount

    # --- reads ------------------------------------------------------------
    def all(self) -> list[tuple[str, np.ndarray]]:
        """The whole gallery as [(canonical, embedding), ...] for pure matching."""
        out = []
        for r in self.db.execute("SELECT canonical, embedding FROM faces"):
            out.append((r["canonical"], np.frombuffer(r["embedding"], dtype=np.float32)))
        return out

    def names(self) -> list[str]:
        return [r["canonical"] for r in
                self.db.execute("SELECT DISTINCT canonical FROM faces ORDER BY canonical")]

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) c FROM faces").fetchone()["c"]

    def identify(self, embedding: np.ndarray,
                 threshold: float = DEFAULT_THRESHOLD) -> tuple[str | None, float]:
        """Best (name, score) for an embedding; (None, best_score) if none >= threshold."""
        return best_match(embedding, self.all(), threshold)
