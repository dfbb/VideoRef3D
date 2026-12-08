"""SQLite FTS5 motion index (with CJK bigrams), dedup ingest tracking, and ``missing_clips`` queue."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np

from videoref3d.schema.constants import (
    FPS,
    VREF22_CANONICAL_HEIGHT_M,
    VREF22_HIP_HEIGHT_M,
)

_TOKEN_PATTERN = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+|[A-Za-z0-9]+",
    re.UNICODE,
)
_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+")
_FTS_RESERVED = frozenset({"and", "or", "not", "near"})
_MAX_QUERY_TOKENS = 32


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def build_cjk_bigrams(text: str) -> str:
    """Extract overlapping CJK bigrams and unigrams so FTS5 matches Chinese without ICU."""
    if not text:
        return ""
    tokens: list[str] = []
    for match in _CJK_PATTERN.finditer(text):
        run = match.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
            tokens.extend(run)
    return " ".join(tokens)


def tokenize_query(raw_query: str) -> list[str]:
    """Split a bilingual query into safe lowercase Latin/numeric and CJK bigram tokens."""
    if not raw_query:
        return []
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    for match in _TOKEN_PATTERN.finditer(raw_query):
        piece = match.group(0)
        if _CJK_PATTERN.fullmatch(piece):
            if len(piece) == 1:
                _add(piece)
            else:
                for i in range(len(piece) - 1):
                    _add(piece[i : i + 2])
        else:
            _add(piece.lower())

    non_reserved = [t for t in tokens if t not in _FTS_RESERVED]
    selected = non_reserved if non_reserved else tokens
    return selected[:_MAX_QUERY_TOKENS]


def sanitize_fts_query(raw_query: str, *, operator: Literal["OR", "AND"] = "OR") -> str:
    """Sanitize arbitrary user text into an FTS5 MATCH string that cannot raise syntax errors.

    Strips quotes, hyphens, colons, slashes, wildcards, parentheses, carets, and boolean
    syntax by extracting only alphanumeric and CJK tokens and wrapping each token in quotes.
    Returns ``""`` when no searchable tokens remain.
    """
    tokens = tokenize_query(raw_query)
    if not tokens:
        return ""
    joiner = " AND " if operator == "AND" else " OR "
    quoted = [f'"{tok.replace(chr(34), "")}"' for tok in tokens]
    return joiner.join(quoted)


def normalize_missing_query(raw_query: str) -> str:
    """Normalize query text for ``missing_clips`` deduplication."""
    return " ".join(raw_query.strip().lower().split())


@dataclass
class ClipRecord:
    """SQLite catalog entry for a canonical ``.vrefclip.npz`` motion clip."""

    clip_id: str
    title: str
    category: str
    file_path: str
    duration_frames: int
    fps: int = FPS
    motion_type: Literal["root_motion", "in_place"] = "root_motion"
    displacement_xz: float = 0.0
    delta_yaw_deg: float = 0.0
    is_loopable: bool = False
    has_airtime: bool = False
    source_hip_height_m: float = VREF22_HIP_HEIGHT_M
    source_height_m: float = VREF22_CANONICAL_HEIGHT_M
    hand_pose: str = "relaxed"
    tags: list[str] = field(default_factory=list)
    summary_en: str = ""
    summary_zh: str = ""
    strike_candidates: list[int] = field(default_factory=list)
    quality_flags: list[str] = field(default_factory=list)
    source_file: str = ""
    rig_profile: str = ""
    entry_feat_bytes: bytes | None = None
    exit_feat_bytes: bytes | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def entry_feat_array(self) -> np.ndarray | None:
        if not self.entry_feat_bytes:
            return None
        return np.frombuffer(self.entry_feat_bytes, dtype=np.float16)

    def exit_feat_array(self) -> np.ndarray | None:
        if not self.exit_feat_bytes:
            return None
        return np.frombuffer(self.exit_feat_bytes, dtype=np.float16)


@dataclass
class ClipPairRecord:
    """Paired two-actor combat / interaction encounter linking two ``ClipRecord`` rows."""

    pair_id: str
    attacker_clip_id: str
    defender_clip_id: str
    rel_dx: float = 0.0
    rel_dz: float = 1.2
    rel_dyaw_deg: float = 180.0
    hit_frame: int = 0
    bone_a: str = "RightHand"
    bone_b: str = "Chest"
    min_dist_m: float = 0.1
    category: str = "paired_strike"
    title: str = ""
    summary_en: str = ""
    summary_zh: str = ""
    tags: list[str] = field(default_factory=list)
    source: str = "auto"


@dataclass
class MissingClipRecord:
    """Logged low-confidence query queued for offline motion backfill."""

    id: int
    query: str
    query_norm: str
    category: str
    pair_mode: bool
    count: int
    suggested_prompt: str
    source_prompt: str
    created_at: str
    updated_at: str


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS clips (
    clip_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    file_path TEXT NOT NULL,
    duration_frames INTEGER NOT NULL,
    fps INTEGER NOT NULL DEFAULT 24,
    motion_type TEXT NOT NULL DEFAULT 'root_motion',
    displacement_xz REAL NOT NULL DEFAULT 0.0,
    delta_yaw_deg REAL NOT NULL DEFAULT 0.0,
    is_loopable INTEGER NOT NULL DEFAULT 0,
    has_airtime INTEGER NOT NULL DEFAULT 0,
    source_hip_height_m REAL NOT NULL DEFAULT 1.0,
    source_height_m REAL NOT NULL DEFAULT 1.760515,
    hand_pose TEXT NOT NULL DEFAULT 'relaxed',
    tags_json TEXT NOT NULL DEFAULT '[]',
    summary_en TEXT NOT NULL DEFAULT '',
    summary_zh TEXT NOT NULL DEFAULT '',
    strike_candidates_json TEXT NOT NULL DEFAULT '[]',
    quality_flags_json TEXT NOT NULL DEFAULT '[]',
    source_file TEXT NOT NULL DEFAULT '',
    rig_profile TEXT NOT NULL DEFAULT '',
    entry_feat BLOB,
    exit_feat BLOB,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_clips_category ON clips(category);

CREATE VIRTUAL TABLE IF NOT EXISTS clips_fts USING fts5(
    clip_id UNINDEXED,
    title,
    category,
    tags,
    summary_en,
    summary_zh,
    cjk_bigrams,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS clip_pairs (
    pair_id TEXT PRIMARY KEY,
    attacker_clip_id TEXT NOT NULL,
    defender_clip_id TEXT NOT NULL,
    rel_dx REAL NOT NULL DEFAULT 0.0,
    rel_dz REAL NOT NULL DEFAULT 1.2,
    rel_dyaw_deg REAL NOT NULL DEFAULT 180.0,
    hit_frame INTEGER NOT NULL DEFAULT 0,
    bone_a TEXT NOT NULL DEFAULT 'RightHand',
    bone_b TEXT NOT NULL DEFAULT 'Chest',
    min_dist_m REAL NOT NULL DEFAULT 0.1,
    category TEXT NOT NULL DEFAULT 'paired_strike',
    title TEXT NOT NULL DEFAULT '',
    summary_en TEXT NOT NULL DEFAULT '',
    summary_zh TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL DEFAULT 'auto'
);

CREATE INDEX IF NOT EXISTS idx_pairs_atk ON clip_pairs(attacker_clip_id);
CREATE INDEX IF NOT EXISTS idx_pairs_def ON clip_pairs(defender_clip_id);

CREATE TABLE IF NOT EXISTS missing_clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    query_norm TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '',
    pair_mode INTEGER NOT NULL DEFAULT 0,
    count INTEGER NOT NULL DEFAULT 1,
    suggested_prompt TEXT NOT NULL DEFAULT '',
    source_prompt TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(query_norm, category, pair_mode)
);

CREATE TABLE IF NOT EXISTS ingest_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_sha256 TEXT NOT NULL,
    action_name TEXT NOT NULL,
    armature_index INTEGER NOT NULL DEFAULT 0,
    clip_id TEXT NOT NULL,
    source_file TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(file_sha256, action_name, armature_index)
);

CREATE TABLE IF NOT EXISTS ingest_errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT NOT NULL,
    action_name TEXT NOT NULL DEFAULT '',
    armature_index INTEGER NOT NULL DEFAULT 0,
    error_message TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

_CLIP_COLUMNS = (
    "clip_id, title, category, file_path, duration_frames, fps, motion_type, "
    "displacement_xz, delta_yaw_deg, is_loopable, has_airtime, source_hip_height_m, "
    "source_height_m, hand_pose, tags_json, summary_en, summary_zh, "
    "strike_candidates_json, quality_flags_json, source_file, rig_profile, "
    "entry_feat, exit_feat, metadata_json"
)


class MotionStore:
    """Persistent SQLite FTS5 catalog + optional ``embeddings.npy`` float16 vector store."""

    def __init__(self, db_path: Path | str, embeddings_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embeddings_path = (
            Path(embeddings_path)
            if embeddings_path is not None
            else self.db_path.parent / "embeddings.npy"
        )
        self.embedding_ids_path = self.embeddings_path.with_name("embedding_ids.json")
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()
        self._version: int = 1

    @property
    def version(self) -> int:
        """Monotonic mutation counter used by ``HybridRetriever`` to invalidate RAM caches."""
        return self._version

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _row_to_clip(row: sqlite3.Row) -> ClipRecord:
        motion_type_raw = str(row["motion_type"])
        motion_type: Literal["root_motion", "in_place"] = (
            "in_place" if motion_type_raw == "in_place" else "root_motion"
        )
        return ClipRecord(
            clip_id=str(row["clip_id"]),
            title=str(row["title"]),
            category=str(row["category"]),
            file_path=str(row["file_path"]),
            duration_frames=int(row["duration_frames"]),
            fps=int(row["fps"]),
            motion_type=motion_type,
            displacement_xz=float(row["displacement_xz"]),
            delta_yaw_deg=float(row["delta_yaw_deg"]),
            is_loopable=bool(row["is_loopable"]),
            has_airtime=bool(row["has_airtime"]),
            source_hip_height_m=float(row["source_hip_height_m"]),
            source_height_m=float(row["source_height_m"]),
            hand_pose=str(row["hand_pose"]),
            tags=list(json.loads(row["tags_json"] or "[]")),
            summary_en=str(row["summary_en"] or ""),
            summary_zh=str(row["summary_zh"] or ""),
            strike_candidates=[int(x) for x in json.loads(row["strike_candidates_json"] or "[]")],
            quality_flags=list(json.loads(row["quality_flags_json"] or "[]")),
            source_file=str(row["source_file"] or ""),
            rig_profile=str(row["rig_profile"] or ""),
            entry_feat_bytes=bytes(row["entry_feat"]) if row["entry_feat"] is not None else None,
            exit_feat_bytes=bytes(row["exit_feat"]) if row["exit_feat"] is not None else None,
            metadata=dict(json.loads(row["metadata_json"] or "{}")),
        )

    @staticmethod
    def _row_to_pair(row: sqlite3.Row) -> ClipPairRecord:
        return ClipPairRecord(
            pair_id=str(row["pair_id"]),
            attacker_clip_id=str(row["attacker_clip_id"]),
            defender_clip_id=str(row["defender_clip_id"]),
            rel_dx=float(row["rel_dx"]),
            rel_dz=float(row["rel_dz"]),
            rel_dyaw_deg=float(row["rel_dyaw_deg"]),
            hit_frame=int(row["hit_frame"]),
            bone_a=str(row["bone_a"]),
            bone_b=str(row["bone_b"]),
            min_dist_m=float(row["min_dist_m"]),
            category=str(row["category"]),
            title=str(row["title"]),
            summary_en=str(row["summary_en"]),
            summary_zh=str(row["summary_zh"]),
            tags=list(json.loads(row["tags_json"] or "[]")),
            source=str(row["source"]),
        )

    @staticmethod
    def _clip_params(rec: ClipRecord, now: str) -> tuple[Any, ...]:
        return (
            rec.clip_id,
            rec.title,
            rec.category,
            rec.file_path,
            int(rec.duration_frames),
            int(rec.fps),
            rec.motion_type,
            float(rec.displacement_xz),
            float(rec.delta_yaw_deg),
            1 if rec.is_loopable else 0,
            1 if rec.has_airtime else 0,
            float(rec.source_hip_height_m),
            float(rec.source_height_m),
            rec.hand_pose,
            json.dumps(rec.tags, ensure_ascii=False),
            rec.summary_en,
            rec.summary_zh,
            json.dumps(rec.strike_candidates),
            json.dumps(rec.quality_flags, ensure_ascii=False),
            rec.source_file,
            rec.rig_profile,
            rec.entry_feat_bytes,
            rec.exit_feat_bytes,
            json.dumps(rec.metadata, ensure_ascii=False),
            now,
        )

    @staticmethod
    def _fts_params(rec: ClipRecord) -> tuple[str, ...]:
        tags_text = " ".join(rec.tags)
        cjk_source = f"{rec.title} {tags_text} {rec.summary_zh}"
        return (
            rec.clip_id,
            rec.title,
            rec.category.replace("_", " "),
            tags_text,
            rec.summary_en,
            rec.summary_zh,
            build_cjk_bigrams(cjk_source),
        )

    def upsert_clip(self, record: ClipRecord) -> None:
        self.upsert_clips([record])

    def upsert_clips(self, records: Sequence[ClipRecord]) -> None:
        """Bulk-upsert ``ClipRecord`` rows and synchronize ``clips_fts`` in one transaction."""
        if not records:
            return
        now = _utc_now()
        clip_rows = [self._clip_params(r, now) for r in records]
        del_rows = [(r.clip_id,) for r in records]
        fts_rows = [self._fts_params(r) for r in records]

        with self._conn:
            self._conn.executemany(
                f"""
                INSERT INTO clips ({_CLIP_COLUMNS}, updated_at)
                VALUES ({",".join(["?"] * 25)})
                ON CONFLICT(clip_id) DO UPDATE SET
                    title=excluded.title,
                    category=excluded.category,
                    file_path=excluded.file_path,
                    duration_frames=excluded.duration_frames,
                    fps=excluded.fps,
                    motion_type=excluded.motion_type,
                    displacement_xz=excluded.displacement_xz,
                    delta_yaw_deg=excluded.delta_yaw_deg,
                    is_loopable=excluded.is_loopable,
                    has_airtime=excluded.has_airtime,
                    source_hip_height_m=excluded.source_hip_height_m,
                    source_height_m=excluded.source_height_m,
                    hand_pose=excluded.hand_pose,
                    tags_json=excluded.tags_json,
                    summary_en=excluded.summary_en,
                    summary_zh=excluded.summary_zh,
                    strike_candidates_json=excluded.strike_candidates_json,
                    quality_flags_json=excluded.quality_flags_json,
                    source_file=excluded.source_file,
                    rig_profile=excluded.rig_profile,
                    entry_feat=excluded.entry_feat,
                    exit_feat=excluded.exit_feat,
                    metadata_json=excluded.metadata_json,
                    updated_at=excluded.updated_at
                """,
                clip_rows,
            )
            self._conn.executemany("DELETE FROM clips_fts WHERE clip_id = ?", del_rows)
            self._conn.executemany(
                """
                INSERT INTO clips_fts (clip_id, title, category, tags, summary_en, summary_zh, cjk_bigrams)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                fts_rows,
            )
        self._version += 1

    def delete_clip(self, clip_id: str) -> bool:
        with self._conn:
            cur = self._conn.execute("DELETE FROM clips WHERE clip_id = ?", (clip_id,))
            self._conn.execute("DELETE FROM clips_fts WHERE clip_id = ?", (clip_id,))
        deleted = cur.rowcount > 0
        if deleted:
            self._version += 1
        return deleted

    def get_clip(self, clip_id: str) -> ClipRecord | None:
        row = self._conn.execute(
            f"SELECT {_CLIP_COLUMNS} FROM clips WHERE clip_id = ?", (clip_id,)
        ).fetchone()
        return self._row_to_clip(row) if row is not None else None

    def get_clips_by_ids(self, clip_ids: Sequence[str]) -> dict[str, ClipRecord]:
        if not clip_ids:
            return {}
        unique_ids = list(dict.fromkeys(clip_ids))
        out: dict[str, ClipRecord] = {}
        # SQLite parameter limit safety (chunk size 500)
        for i in range(0, len(unique_ids), 500):
            chunk = unique_ids[i : i + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT {_CLIP_COLUMNS} FROM clips WHERE clip_id IN ({placeholders})",
                chunk,
            ).fetchall()
            for r in rows:
                rec = self._row_to_clip(r)
                out[rec.clip_id] = rec
        return out

    def list_clips(
        self,
        category: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ClipRecord]:
        if category:
            rows = self._conn.execute(
                f"SELECT {_CLIP_COLUMNS} FROM clips WHERE category = ? ORDER BY clip_id LIMIT ? OFFSET ?",
                (category, int(limit), int(offset)),
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"SELECT {_CLIP_COLUMNS} FROM clips ORDER BY clip_id LIMIT ? OFFSET ?",
                (int(limit), int(offset)),
            ).fetchall()
        return [self._row_to_clip(r) for r in rows]

    def count_clips(self, category: str | None = None) -> int:
        if category:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM clips WHERE category = ?", (category,)
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) FROM clips").fetchone()
        return int(row[0]) if row is not None else 0

    def upsert_pair(self, pair: ClipPairRecord) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO clip_pairs (
                    pair_id, attacker_clip_id, defender_clip_id,
                    rel_dx, rel_dz, rel_dyaw_deg, hit_frame,
                    bone_a, bone_b, min_dist_m, category,
                    title, summary_en, summary_zh, tags_json, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pair_id) DO UPDATE SET
                    attacker_clip_id=excluded.attacker_clip_id,
                    defender_clip_id=excluded.defender_clip_id,
                    rel_dx=excluded.rel_dx,
                    rel_dz=excluded.rel_dz,
                    rel_dyaw_deg=excluded.rel_dyaw_deg,
                    hit_frame=excluded.hit_frame,
                    bone_a=excluded.bone_a,
                    bone_b=excluded.bone_b,
                    min_dist_m=excluded.min_dist_m,
                    category=excluded.category,
                    title=excluded.title,
                    summary_en=excluded.summary_en,
                    summary_zh=excluded.summary_zh,
                    tags_json=excluded.tags_json,
                    source=excluded.source
                """,
                (
                    pair.pair_id,
                    pair.attacker_clip_id,
                    pair.defender_clip_id,
                    float(pair.rel_dx),
                    float(pair.rel_dz),
                    float(pair.rel_dyaw_deg),
                    int(pair.hit_frame),
                    pair.bone_a,
                    pair.bone_b,
                    float(pair.min_dist_m),
                    pair.category,
                    pair.title,
                    pair.summary_en,
                    pair.summary_zh,
                    json.dumps(pair.tags, ensure_ascii=False),
                    pair.source,
                ),
            )
        self._version += 1

    def get_pair(self, pair_id: str) -> ClipPairRecord | None:
        row = self._conn.execute(
            "SELECT * FROM clip_pairs WHERE pair_id = ?", (pair_id,)
        ).fetchone()
        return self._row_to_pair(row) if row is not None else None

    def list_pairs(self, limit: int = 1000) -> list[ClipPairRecord]:
        rows = self._conn.execute(
            "SELECT * FROM clip_pairs ORDER BY pair_id LIMIT ?", (int(limit),)
        ).fetchall()
        return [self._row_to_pair(r) for r in rows]

    def search_fts(
        self,
        query: str,
        category: str | None = None,
        limit: int = 50,
    ) -> list[tuple[str, float]]:
        """Run sanitized FTS5 query and return ``(clip_id, positive_bm25)`` best-first."""
        if limit <= 0:
            return []
        match_and = sanitize_fts_query(query, operator="AND")
        if not match_and:
            return []

        def _exec(match_expr: str, row_limit: int) -> list[tuple[str, float]]:
            # Column weights: clip_id(0), title(3.0), category(1.2), tags(2.5),
            # summary_en(1.5), summary_zh(1.5), cjk_bigrams(2.2)
            if category:
                sql = """
                    SELECT f.clip_id, -bm25(clips_fts, 0.0, 3.0, 1.2, 2.5, 1.5, 1.5, 2.2) AS rel
                    FROM clips_fts AS f
                    JOIN clips AS c ON c.clip_id = f.clip_id
                    WHERE clips_fts MATCH ? AND c.category = ?
                    ORDER BY rel DESC
                    LIMIT ?
                """
                rows = self._conn.execute(sql, (match_expr, category, int(row_limit))).fetchall()
            else:
                sql = """
                    SELECT clip_id, -bm25(clips_fts, 0.0, 3.0, 1.2, 2.5, 1.5, 1.5, 2.2) AS rel
                    FROM clips_fts
                    WHERE clips_fts MATCH ?
                    ORDER BY rel DESC
                    LIMIT ?
                """
                rows = self._conn.execute(sql, (match_expr, int(row_limit))).fetchall()
            return [(str(r["clip_id"]), max(0.0, float(r["rel"]))) for r in rows]

        # Try strict AND first (sub-millisecond on large catalogs when all terms appear).
        results = _exec(match_and, limit)
        if len(results) >= min(limit, 8):
            return results

        match_or = sanitize_fts_query(query, operator="OR")
        if match_or == match_and:
            return results

        or_results = _exec(match_or, limit)
        merged: dict[str, float] = {cid: score for cid, score in results}
        for cid, score in or_results:
            if cid not in merged or score > merged[cid]:
                merged[cid] = score
        ranked = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:limit]

    # --- Ingest deduplication & error isolation ---

    def record_ingest_run(
        self,
        file_sha256: str,
        action_name: str,
        armature_index: int,
        clip_id: str,
        source_file: str = "",
    ) -> None:
        self.record_ingest_runs([(file_sha256, action_name, int(armature_index), clip_id, source_file)])

    def record_ingest_runs(
        self,
        runs: Sequence[tuple[str, str, int, str, str]],
    ) -> None:
        """Bulk-upsert ``(file_sha256, action_name, armature_index, clip_id, source_file)`` in one transaction."""
        if not runs:
            return
        now = _utc_now()
        rows = [
            (str(file_sha256), str(action_name), int(armature_index), str(clip_id), str(source_file), now)
            for file_sha256, action_name, armature_index, clip_id, source_file in runs
        ]
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO ingest_runs (
                    file_sha256, action_name, armature_index, clip_id, source_file, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_sha256, action_name, armature_index) DO UPDATE SET
                    clip_id=excluded.clip_id,
                    source_file=excluded.source_file,
                    created_at=excluded.created_at
                """,
                rows,
            )

    def list_ingest_keys(self) -> set[tuple[str, str, int]]:
        """Return all recorded ``(file_sha256, action_name, armature_index)`` keys in one query."""
        rows = self._conn.execute(
            "SELECT file_sha256, action_name, armature_index FROM ingest_runs"
        ).fetchall()
        return {(str(r[0]), str(r[1]), int(r[2])) for r in rows}

    def has_ingest_run(
        self,
        file_sha256: str,
        action_name: str,
        armature_index: int = 0,
    ) -> bool:
        row = self._conn.execute(
            """
            SELECT 1 FROM ingest_runs
            WHERE file_sha256 = ? AND action_name = ? AND armature_index = ?
            """,
            (file_sha256, action_name, int(armature_index)),
        ).fetchone()
        return row is not None

    def record_ingest_error(
        self,
        source_file: str,
        error_message: str,
        action_name: str = "",
        armature_index: int = 0,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO ingest_errors (
                    source_file, action_name, armature_index, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (source_file, action_name, int(armature_index), error_message, _utc_now()),
            )

    def list_ingest_errors(self, limit: int = 200) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM ingest_errors ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Long-tail missing_clips queue ---

    def record_missing_clip(
        self,
        query: str,
        category: str = "",
        pair_mode: bool = False,
        suggested_prompt: str = "",
        source_prompt: str = "",
    ) -> MissingClipRecord:
        q_norm = normalize_missing_query(query)
        cat = (category or "").strip()
        pm = 1 if pair_mode else 0
        now = _utc_now()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO missing_clips (
                    query, query_norm, category, pair_mode, count,
                    suggested_prompt, source_prompt, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?)
                ON CONFLICT(query_norm, category, pair_mode) DO UPDATE SET
                    count = missing_clips.count + 1,
                    suggested_prompt = CASE
                        WHEN excluded.suggested_prompt != '' THEN excluded.suggested_prompt
                        ELSE missing_clips.suggested_prompt
                    END,
                    source_prompt = CASE
                        WHEN excluded.source_prompt != '' THEN excluded.source_prompt
                        ELSE missing_clips.source_prompt
                    END,
                    updated_at = excluded.updated_at
                """,
                (query.strip(), q_norm, cat, pm, suggested_prompt, source_prompt, now, now),
            )
            row = self._conn.execute(
                """
                SELECT * FROM missing_clips
                WHERE query_norm = ? AND category = ? AND pair_mode = ?
                """,
                (q_norm, cat, pm),
            ).fetchone()
        assert row is not None
        return MissingClipRecord(
            id=int(row["id"]),
            query=str(row["query"]),
            query_norm=str(row["query_norm"]),
            category=str(row["category"]),
            pair_mode=bool(row["pair_mode"]),
            count=int(row["count"]),
            suggested_prompt=str(row["suggested_prompt"]),
            source_prompt=str(row["source_prompt"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def list_missing_clips(self, limit: int = 200) -> list[MissingClipRecord]:
        rows = self._conn.execute(
            "SELECT * FROM missing_clips ORDER BY count DESC, updated_at DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [
            MissingClipRecord(
                id=int(r["id"]),
                query=str(r["query"]),
                query_norm=str(r["query_norm"]),
                category=str(r["category"]),
                pair_mode=bool(r["pair_mode"]),
                count=int(r["count"]),
                suggested_prompt=str(r["suggested_prompt"]),
                source_prompt=str(r["source_prompt"]),
                created_at=str(r["created_at"]),
                updated_at=str(r["updated_at"]),
            )
            for r in rows
        ]

    def delete_missing_clip(self, missing_id: int) -> bool:
        with self._conn:
            cur = self._conn.execute("DELETE FROM missing_clips WHERE id = ?", (int(missing_id),))
        return cur.rowcount > 0

    # --- Optional float16 normalized vector embeddings ---

    def save_embeddings(self, ids: Sequence[str], matrix_fp16: np.ndarray) -> None:
        arr = np.asarray(matrix_fp16, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"embeddings matrix must be 2D (N, D), got {arr.shape}")
        id_list = [str(cid) for cid in ids]
        if len(id_list) != arr.shape[0]:
            raise ValueError(f"ids length ({len(id_list)}) != matrix rows ({arr.shape[0]})")

        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        normed = np.where(norms > 1e-8, arr / np.where(norms > 1e-8, norms, 1.0), 0.0)
        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.embeddings_path, normed.astype(np.float16))
        self.embedding_ids_path.write_text(
            json.dumps(id_list, ensure_ascii=False), encoding="utf-8"
        )
        self._version += 1

    def load_embeddings(self) -> tuple[list[str], np.ndarray] | None:
        if not self.embeddings_path.exists() or not self.embedding_ids_path.exists():
            return None
        ids = json.loads(self.embedding_ids_path.read_text(encoding="utf-8"))
        mat = np.load(self.embeddings_path, allow_pickle=False)
        if mat.ndim != 2 or len(ids) != mat.shape[0]:
            raise ValueError(
                f"Corrupt embedding index: {len(ids)} ids vs matrix shape {mat.shape}"
            )
        return [str(x) for x in ids], np.asarray(mat, dtype=np.float16)
