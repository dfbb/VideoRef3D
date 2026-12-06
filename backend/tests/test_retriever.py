"""Unit tests for MotionStore (SQLite FTS5 + CJK bigrams) and HybridRetriever."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import numpy as np

from videoref3d.motions.retriever import HybridRetriever
from videoref3d.motions.starters import populate_starter_library
from videoref3d.motions.store import ClipRecord, MotionStore

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "assets"


class _PrecomputedEmbedder:
    """Offline mock embedder returning precomputed normalized vectors with near-zero overhead."""

    def __init__(self, mapping: dict[str, np.ndarray], default_vec: np.ndarray) -> None:
        self._mapping = mapping
        self._default = default_vec

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._mapping.get(t, self._default) for t in texts], axis=0)


def test_fts5_bilingual_and_pair_retrieval(tmp_path: Path) -> None:
    lib_dir = tmp_path / "motion_lib"
    populate_starter_library(lib_dir, ASSETS_DIR)

    store = MotionStore(lib_dir / "index.sqlite", lib_dir / "embeddings.npy")
    try:
        retriever = HybridRetriever(store, embedder=None, min_score=0.35)

        res_en = retriever.search("flying kick block", paired=True, limit=5)
        assert not res_en.is_placeholder
        assert res_en.candidates
        assert res_en.best_pair_id == "pair_flying_kick_vs_block"
        assert res_en.candidates[0].pair_id == "pair_flying_kick_vs_block"
        assert res_en.candidates[0].clip_id == "pair_flying_kick_vs_block_atk"
        assert res_en.best_partner_clip_id == "pair_flying_kick_vs_block_def"

        res_zh = retriever.search("飞踢 格挡", paired=True, limit=5)
        assert not res_zh.is_placeholder
        assert res_zh.candidates
        assert res_zh.best_pair_id == "pair_flying_kick_vs_block"
        assert res_zh.candidates[0].pair_id == "pair_flying_kick_vs_block"
        assert res_zh.best_partner_clip_id == "pair_flying_kick_vs_block_def"

        # Single-actor Chinese query
        res_guard = retriever.search("格斗 防御 站姿", paired=False, limit=5)
        assert res_guard.candidates
        assert res_guard.candidates[0].clip_id == "combat_guard"
    finally:
        store.close()


def test_fts5_special_chars_sanitized(tmp_path: Path) -> None:
    """Review Focus #3: FTS5 syntax-breaking queries must NEVER raise OperationalError."""
    lib_dir = tmp_path / "motion_lib"
    populate_starter_library(lib_dir, ASSETS_DIR)

    store = MotionStore(lib_dir / "index.sqlite")
    try:
        retriever = HybridRetriever(store, embedder=None, min_score=0.35)
        tricky_queries = [
            '"high-kick" (R): fast/spin* ^OR AND ""',
            "",
            "   ",
            '"""---:::***((()))^^^///\\\\',
            "NOT OR AND NEAR",
            "title:kick -block +punch",
            "飞踢: (高段)/格挡* -闪避",
            "jab's \"cross\" [hook] {uppercut}; DROP TABLE clips;--",
        ]
        for q in tricky_queries:
            rows = store.search_fts(q, limit=5)
            assert isinstance(rows, list)
            res = retriever.search(q, limit=5, log_missing=False)
            assert isinstance(res.candidates, list)
    finally:
        store.close()


def test_missing_clip_logged_and_incremented(tmp_path: Path) -> None:
    lib_dir = tmp_path / "motion_lib"
    populate_starter_library(lib_dir, ASSETS_DIR)

    store = MotionStore(lib_dir / "index.sqlite")
    try:
        retriever = HybridRetriever(store, embedder=None, min_score=0.35)
        r1 = retriever.search(
            "quantum trampoline saxophone waltz",
            category="acrobatic",
            paired=False,
            source_prompt="hero plays saxophone on trampoline",
        )
        assert r1.is_placeholder is True
        assert len(r1.candidates) >= 1  # Always returns nearest fallback candidate

        missing = store.list_missing_clips()
        assert len(missing) == 1
        assert missing[0].count == 1
        assert missing[0].category == "acrobatic"
        assert missing[0].pair_mode is False

        # Repeat with different casing/whitespace -> increments count to 2
        r2 = retriever.search(
            "  Quantum   Trampoline Saxophone Waltz ",
            category="acrobatic",
            paired=False,
            source_prompt="hero plays saxophone on trampoline again",
        )
        assert r2.is_placeholder is True
        missing2 = store.list_missing_clips()
        assert len(missing2) == 1
        assert missing2[0].count == 2

        assert store.delete_missing_clip(missing2[0].id) is True
        assert store.list_missing_clips() == []
    finally:
        store.close()


def test_5000_clip_local_index_under_20ms(tmp_path: Path) -> None:
    """Gate C: 5,000-clip hybrid FTS5 + (5000, 384) fp16 vector retrieval median & p95 < 20 ms."""
    rng = np.random.default_rng(2026)
    n_clips = 5000
    dim = 384

    categories = ("combat_kick", "combat_punch", "combat_block", "locomotion", "dodge", "idle")
    actions = (
        ("roundhouse kick high", "高段回旋踢"),
        ("flying jump kick", "腾空飞踢"),
        ("jab straight punch", "刺拳直拳"),
        ("shield parry block", "招架格挡"),
        ("sprint run forward", "向前冲刺"),
        ("weave duck dodge", "摇闪躲避"),
    )

    store = MotionStore(tmp_path / "index.sqlite", tmp_path / "embeddings.npy")
    try:
        records: list[ClipRecord] = []
        ids: list[str] = []
        base_feat = np.zeros(132, dtype=np.float16).tobytes()
        for i in range(n_clips):
            cid = f"clip_{i:05d}"
            ids.append(cid)
            cat = categories[i % len(categories)]
            en, zh = actions[i % len(actions)]
            records.append(
                ClipRecord(
                    clip_id=cid,
                    title=f"{en} v{i}",
                    category=cat,
                    file_path=f"clips/{cid[:2]}/{cid}.vrefclip.npz",
                    duration_frames=24 + (i % 96),
                    motion_type="root_motion" if i % 2 == 0 else "in_place",
                    displacement_xz=float((i % 25) * 0.12),
                    tags=[cat, en.split()[0], en.split()[1], zh],
                    summary_en=f"Synthetic martial arts motion {en} variant {i}",
                    summary_zh=f"合成武术动作 {zh} 变体 {i}",
                    entry_feat_bytes=base_feat,
                    exit_feat_bytes=base_feat,
                )
            )
        store.upsert_clips(records)

        mat = rng.normal(size=(n_clips, dim)).astype(np.float32)
        mat /= np.linalg.norm(mat, axis=-1, keepdims=True)
        store.save_embeddings(ids, mat.astype(np.float16))

        target_indices = [12, 345, 789, 1234, 1999, 2500, 3111, 3777, 4222, 4998]
        queries = [
            (f"{actions[idx % len(actions)][0]} v{idx}", mat[idx], idx)
            for idx in target_indices
        ]
        embedder = _PrecomputedEmbedder({q: v for q, v, _ in queries}, mat[0])
        retriever = HybridRetriever(store, embedder=embedder, min_score=0.35)
        prev_feat = np.zeros(132, dtype=np.float16)

        # Warm cache once (load embeddings into RAM)
        _ = retriever.search(queries[0][0], target_duration_frames=48, prev_exit_feat=prev_feat, limit=5)

        elapsed_ms: list[float] = []
        for q, _, expected_idx in queries:
            t0 = time.perf_counter()
            res = retriever.search(
                q,
                target_duration_frames=24 + (expected_idx % 96),
                target_displacement_m=float((expected_idx % 25) * 0.12),
                prev_exit_feat=prev_feat,
                limit=5,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            elapsed_ms.append(dt)
            assert res.candidates[0].clip_id == f"clip_{expected_idx:05d}"
            assert not res.is_placeholder

        med = statistics.median(elapsed_ms)
        p95 = sorted(elapsed_ms)[int(0.95 * (len(elapsed_ms) - 1))]
        assert med < 20.0, f"Median query latency too high: {med:.2f} ms ({elapsed_ms})"
        assert p95 < 20.0, f"P95 query latency too high: {p95:.2f} ms ({elapsed_ms})"
    finally:
        store.close()


def test_ingest_dedup_key_multi_take(tmp_path: Path) -> None:
    store = MotionStore(tmp_path / "index.sqlite")
    try:
        sha = "a" * 64
        assert not store.has_ingest_run(sha, "Idle", 0)
        store.record_ingest_run(sha, "Idle", 0, "clip_idle", source_file="pack.fbx")
        store.record_ingest_run(sha, "Kick", 0, "clip_kick", source_file="pack.fbx")
        store.record_ingest_run(sha, "Kick", 1, "clip_kick_def", source_file="pack.fbx")

        assert store.has_ingest_run(sha, "Idle", 0)
        assert store.has_ingest_run(sha, "Kick", 0)
        assert store.has_ingest_run(sha, "Kick", 1)
        assert not store.has_ingest_run(sha, "Punch", 0)

        # Updating same key is idempotent (upsert)
        store.record_ingest_run(sha, "Idle", 0, "clip_idle_v2", source_file="pack.fbx")
        assert store.has_ingest_run(sha, "Idle", 0)

        # Ingest error isolation logging
        store.record_ingest_error("broken.fbx", "bad header", action_name="Take01", armature_index=0)
        errs = store.list_ingest_errors()
        assert len(errs) == 1
        assert errs[0]["source_file"] == "broken.fbx"
        assert "bad header" in errs[0]["error_message"]
    finally:
        store.close()
