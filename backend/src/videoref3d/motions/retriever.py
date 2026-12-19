"""Two-stage local hybrid retriever (SQLite FTS5 + NumPy float16 vector index + pose continuity)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from videoref3d.motions.store import (
    ClipPairRecord,
    ClipRecord,
    MotionStore,
    tokenize_query,
)
from videoref3d.schema.models import ClipCandidate

W_SEM = 0.45
W_FTS = 0.25
W_DUR = 0.12
W_DISP = 0.08
W_POSE = 0.10


class EmbeddingProvider(Protocol):
    """Minimal synchronous text-embedding interface (local ONNX or cached client)."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return ``(len(texts), D)`` float embedding matrix."""
        ...


@dataclass
class RetrievalResult:
    """Ranked Top-K retrieval result with placeholder fallback and pair linkage metadata."""

    candidates: list[ClipCandidate]
    is_placeholder: bool
    best_pair_id: str | None = None
    best_partner_clip_id: str | None = None
    partner_clip_ids: dict[str, str] = field(default_factory=dict)
    query_ms: float = 0.0


def _token_overlap_score(query_tokens: list[str], text_parts: tuple[str, ...]) -> float:
    if not query_tokens:
        return 0.0
    haystack = " ".join(text_parts).lower()
    if not haystack:
        return 0.0
    hits = sum(1 for tok in query_tokens if tok in haystack)
    return hits / float(len(query_tokens))


def _pose_continuity_score(prev_exit: np.ndarray, entry_bytes: bytes | None) -> float | None:
    if entry_bytes is None or len(entry_bytes) != 132 * 2:
        return None
    entry = np.frombuffer(entry_bytes, dtype=np.float16).astype(np.float32)
    prev = prev_exit.astype(np.float32, copy=False).reshape(-1)
    if prev.shape != (132,):
        return None
    diff_pos = entry[:66] - prev[:66]
    diff_vel = entry[66:] - prev[66:]
    rmse_pos = float(np.sqrt(np.mean(diff_pos * diff_pos)))
    rmse_vel = float(np.sqrt(np.mean(diff_vel * diff_vel)))
    score = 0.6 * math.exp(-rmse_pos / 0.40) + 0.4 * math.exp(-rmse_vel / 1.80)
    return max(0.0, min(1.0, score))


def _duration_score(actual_frames: int, target_frames: int) -> float:
    denom = max(float(target_frames), 12.0)
    return math.exp(-abs(float(actual_frames) - float(target_frames)) / denom)


def _displacement_score(actual_m: float, target_m: float) -> float:
    denom = max(abs(float(target_m)), 0.5)
    return math.exp(-abs(float(actual_m) - float(target_m)) / denom)


def _bm25_to_unit(raw_bm25: float) -> float:
    if raw_bm25 <= 0.0:
        return 0.0
    return 1.0 - math.exp(-raw_bm25 * 0.18)


def _suggest_backfill_prompt(query: str, category: str | None, paired: bool) -> str:
    mode = "two-person paired combat animation" if paired else "single-character 3D motion clip"
    cat_hint = f" ({category})" if category else ""
    return f"Generate {mode}{cat_hint} at 24fps Y-up: {query.strip()}"


class HybridRetriever:
    """Fast local hybrid motion retriever combining FTS5, NumPy cosine search, and kinematics.

    Composite score:
        ``0.45*sem + 0.25*fts + 0.12*dur + 0.08*disp + 0.10*pose_cont``
    automatically renormalized across active terms (e.g. when ``embedder is None``
    or ``prev_exit_feat is None``).
    """

    def __init__(
        self,
        store: MotionStore,
        embedder: EmbeddingProvider | None = None,
        min_score: float = 0.35,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.min_score = float(min_score)

        self._cached_version: int = -1
        self._emb_ids: list[str] = []
        self._emb_id_to_row: dict[str, int] = {}
        self._emb_f32: np.ndarray | None = None
        self._pairs: list[ClipPairRecord] = []

    def invalidate_cache(self) -> None:
        self._cached_version = -1

    def _ensure_cache(self) -> None:
        cur_ver = self.store.version
        if cur_ver == self._cached_version:
            return
        loaded = self.store.load_embeddings()
        if loaded is not None and len(loaded[0]) > 0:
            ids, mat_fp16 = loaded
            mat_f32 = np.ascontiguousarray(mat_fp16, dtype=np.float32)
            norms = np.linalg.norm(mat_f32, axis=-1, keepdims=True)
            safe = norms > 1e-8
            mat_f32 = np.where(safe, mat_f32 / np.where(safe, norms, 1.0), 0.0)
            self._emb_ids = ids
            self._emb_id_to_row = {cid: idx for idx, cid in enumerate(ids)}
            self._emb_f32 = np.ascontiguousarray(mat_f32, dtype=np.float32)
        else:
            self._emb_ids = []
            self._emb_id_to_row = {}
            self._emb_f32 = None
        self._pairs = self.store.list_pairs(limit=10000)
        self._cached_version = cur_ver

    def _compute_composite(
        self,
        *,
        s_sem: float | None,
        s_fts: float,
        s_dur: float | None,
        s_disp: float | None,
        s_pose: float | None,
        has_query: bool,
        category_match: bool | None,
    ) -> float:
        num = 0.0
        den = 0.0
        if s_sem is not None:
            num += W_SEM * s_sem
            den += W_SEM
        if has_query:
            num += W_FTS * s_fts
            den += W_FTS
        if s_dur is not None:
            num += W_DUR * s_dur
            den += W_DUR
        if s_disp is not None:
            num += W_DISP * s_disp
            den += W_DISP
        if s_pose is not None:
            num += W_POSE * s_pose
            den += W_POSE

        score = (num / den) if den > 0.0 else 0.0

        # Do not let incidental duration/pose similarity mark a completely unmatched query as matched.
        if has_query:
            sem_ok = s_sem is not None and s_sem >= 0.22
            fts_ok = s_fts >= 0.08
            if not sem_ok and not fts_ok:
                score = min(score, max(0.0, self.min_score - 0.12))

        if category_match is False:
            score *= 0.72

        return round(max(0.0, min(1.0, float(score))), 6)

    def _vector_shortlist(
        self,
        query: str,
        shortlist_k: int,
        query_embedding: np.ndarray | None,
    ) -> tuple[dict[str, float], np.ndarray | None]:
        if self._emb_f32 is None or self._emb_f32.shape[0] == 0:
            return {}, None
        q_raw: np.ndarray | None = None
        if query_embedding is not None:
            q_raw = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        elif self.embedder is not None and query.strip():
            embs = np.asarray(self.embedder.embed([query]), dtype=np.float32)
            q_raw = embs[0].reshape(-1) if embs.ndim == 2 else embs.reshape(-1)
        if q_raw is None or q_raw.shape[0] != self._emb_f32.shape[1]:
            return {}, None

        q_norm = float(np.linalg.norm(q_raw))
        if q_norm <= 1e-8:
            return {}, None
        q_unit = q_raw / q_norm

        sims = self._emb_f32 @ q_unit  # BLAS sgemv (~0.3 ms for 5000 x 384)
        n = sims.shape[0]
        k = min(shortlist_k, n)
        if k < n:
            top_idx = np.argpartition(sims, -k)[-k:]
        else:
            top_idx = np.arange(n)

        sem_scores: dict[str, float] = {}
        for idx in top_idx.tolist():
            val = float(sims[idx])
            sem_scores[self._emb_ids[idx]] = max(0.0, min(1.0, val))
        return sem_scores, sims

    def search(
        self,
        query: str,
        category: str | None = None,
        paired: bool = False,
        target_duration_frames: int | None = None,
        target_displacement_m: float | None = None,
        prev_exit_feat: np.ndarray | None = None,
        limit: int = 5,
        *,
        log_missing: bool = True,
        source_prompt: str = "",
        query_embedding: np.ndarray | None = None,
    ) -> RetrievalResult:
        """Retrieve ranked Top-K ``ClipCandidate`` items with optional paired-encounter priority."""
        t0 = time.perf_counter()
        self._ensure_cache()

        lim = max(1, int(limit))
        shortlist_k = max(lim * 8, 48)
        q_clean = (query or "").strip()
        q_tokens = tokenize_query(q_clean)
        has_query = len(q_tokens) > 0

        # Stage 1: Vector top-K + FTS5 top-K
        sem_map, full_sims = self._vector_shortlist(q_clean, shortlist_k, query_embedding)
        fts_hits = self.store.search_fts(q_clean, category=None, limit=shortlist_k) if has_query else []
        fts_map: dict[str, float] = dict(fts_hits)

        sem_active = full_sims is not None
        candidates: list[ClipCandidate] = []
        partner_map: dict[str, str] = {}

        if paired and self._pairs:
            pair_clip_ids = [p.attacker_clip_id for p in self._pairs]
            pair_recs = self.store.get_clips_by_ids(pair_clip_ids)
            scored_pairs: list[tuple[float, ClipPairRecord, ClipRecord]] = []
            for pair in self._pairs:
                atk = pair_recs.get(pair.attacker_clip_id)
                if atk is None:
                    continue
                bm25_atk = fts_map.get(pair.attacker_clip_id, 0.0)
                bm25_def = fts_map.get(pair.defender_clip_id, 0.0)
                bm25_best = max(bm25_atk, bm25_def)
                overlap = _token_overlap_score(
                    q_tokens,
                    (
                        pair.pair_id.replace("_", " "),
                        pair.title,
                        pair.summary_en,
                        pair.summary_zh,
                        " ".join(pair.tags),
                        atk.title,
                        atk.summary_en,
                        atk.summary_zh,
                        " ".join(atk.tags),
                    ),
                )
                s_fts = (
                    0.50 * _bm25_to_unit(bm25_best) + 0.50 * overlap
                    if bm25_best > 0.0
                    else overlap * 0.85
                )

                s_sem: float | None = None
                if sem_active and full_sims is not None:
                    row_a = self._emb_id_to_row.get(pair.attacker_clip_id)
                    row_d = self._emb_id_to_row.get(pair.defender_clip_id)
                    vals = [
                        max(0.0, min(1.0, float(full_sims[r])))
                        for r in (row_a, row_d)
                        if r is not None
                    ]
                    s_sem = max(vals) if vals else 0.0

                s_dur = (
                    _duration_score(atk.duration_frames, target_duration_frames)
                    if target_duration_frames is not None and target_duration_frames > 0
                    else None
                )
                s_disp = (
                    _displacement_score(atk.displacement_xz, target_displacement_m)
                    if target_displacement_m is not None
                    else None
                )
                s_pose = (
                    _pose_continuity_score(prev_exit_feat, atk.entry_feat_bytes)
                    if prev_exit_feat is not None
                    else None
                )
                cat_match = (pair.category == category or atk.category == category) if category else None
                # Prevent unrelated pairs (e.g. sitting/idle _a/_b pairs) from hijacking paired combat queries
                if has_query:
                    has_text_hit = s_fts >= 0.18 or (s_sem is not None and s_sem >= 0.42)
                    has_valid_cat = bool(cat_match) and (pair.category not in ("idle", "gesture"))
                    if not has_text_hit and not has_valid_cat:
                        continue
                score = self._compute_composite(
                    s_sem=s_sem,
                    s_fts=s_fts,
                    s_dur=s_dur,
                    s_disp=s_disp,
                    s_pose=s_pose,
                    has_query=has_query,
                    category_match=cat_match,
                )
                scored_pairs.append((score, pair, atk))

            scored_pairs.sort(key=lambda item: (item[0], item[1].pair_id), reverse=True)
            for score, pair, atk in scored_pairs[:lim]:
                candidates.append(
                    ClipCandidate(
                        clip_id=atk.clip_id,
                        pair_id=pair.pair_id,
                        score=score,
                        title=pair.title or atk.title,
                        category=pair.category or atk.category,
                        duration_frames=atk.duration_frames,
                        motion_type=atk.motion_type,
                        tags=list(pair.tags or atk.tags),
                    )
                )
                partner_map[atk.clip_id] = pair.defender_clip_id

        # Single-clip scoring (or filling remaining slots when paired has fewer than limit)
        if not paired or not candidates:
            shortlist_ids = list(dict.fromkeys([*sem_map.keys(), *fts_map.keys()]))
            if not shortlist_ids:
                fallback = self.store.list_clips(category=category, limit=lim)
                if not fallback and category:
                    fallback = self.store.list_clips(category=None, limit=lim)
                shortlist_ids = [r.clip_id for r in fallback]

            recs = self.store.get_clips_by_ids(shortlist_ids)
            scored: list[tuple[float, ClipRecord]] = []
            for cid in shortlist_ids:
                rec = recs.get(cid)
                if rec is None:
                    continue
                bm25 = fts_map.get(cid, 0.0)
                overlap = _token_overlap_score(
                    q_tokens,
                    (
                        rec.clip_id.replace("_", " "),
                        rec.title,
                        rec.category.replace("_", " "),
                        rec.summary_en,
                        rec.summary_zh,
                        " ".join(rec.tags),
                    ),
                )
                s_fts = (
                    0.55 * _bm25_to_unit(bm25) + 0.45 * overlap
                    if bm25 > 0.0
                    else overlap * 0.80
                )

                s_sem_s: float | None = None
                if sem_active and full_sims is not None:
                    r_idx = self._emb_id_to_row.get(cid)
                    s_sem_s = max(0.0, min(1.0, float(full_sims[r_idx]))) if r_idx is not None else 0.0

                s_dur = (
                    _duration_score(rec.duration_frames, target_duration_frames)
                    if target_duration_frames is not None and target_duration_frames > 0
                    else None
                )
                s_disp = (
                    _displacement_score(rec.displacement_xz, target_displacement_m)
                    if target_displacement_m is not None
                    else None
                )
                s_pose = (
                    _pose_continuity_score(prev_exit_feat, rec.entry_feat_bytes)
                    if prev_exit_feat is not None
                    else None
                )
                cat_match = (rec.category == category) if category else None
                score = self._compute_composite(
                    s_sem=s_sem_s,
                    s_fts=s_fts,
                    s_dur=s_dur,
                    s_disp=s_disp,
                    s_pose=s_pose,
                    has_query=has_query,
                    category_match=cat_match,
                )
                scored.append((score, rec))

            scored.sort(key=lambda item: (item[0], item[1].clip_id), reverse=True)
            for score, rec in scored[:lim]:
                candidates.append(
                    ClipCandidate(
                        clip_id=rec.clip_id,
                        pair_id=None,
                        score=score,
                        title=rec.title,
                        category=rec.category,
                        duration_frames=rec.duration_frames,
                        motion_type=rec.motion_type,
                        tags=list(rec.tags),
                    )
                )

        top_score = candidates[0].score if candidates else 0.0
        is_placeholder = bool(has_query and (not candidates or top_score < self.min_score))
        if is_placeholder and log_missing:
            self.store.record_missing_clip(
                query=q_clean,
                category=category or "",
                pair_mode=paired,
                suggested_prompt=_suggest_backfill_prompt(q_clean, category, paired),
                source_prompt=source_prompt,
            )

        best_pair_id = candidates[0].pair_id if candidates else None
        best_partner = partner_map.get(candidates[0].clip_id) if (candidates and best_pair_id) else None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            candidates=candidates,
            is_placeholder=is_placeholder,
            best_pair_id=best_pair_id,
            best_partner_clip_id=best_partner,
            partner_clip_ids=partner_map,
            query_ms=dt_ms,
        )
