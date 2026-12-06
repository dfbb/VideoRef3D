"""Automatic and manifest-driven two-actor combat / interaction clip pairing."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from videoref3d.motions.clip_io import MotionClip
from videoref3d.motions.skeleton import forward_kinematics
from videoref3d.motions.store import ClipPairRecord, ClipRecord
from videoref3d.schema.constants import VREF22_INDEX

_DEFAULT_REL_DX: float = 0.0
_DEFAULT_REL_DZ: float = 1.2
_DEFAULT_REL_DYAW_DEG: float = 180.0

_ATTACKER_EFFECTORS: tuple[str, ...] = (
    "RightHand",
    "LeftHand",
    "RightFoot",
    "LeftFoot",
    "RightShin",
    "LeftShin",
    "RightForeArm",
    "LeftForeArm",
)
_DEFENDER_TARGETS: tuple[str, ...] = (
    "Head",
    "Neck1",
    "Chest",
    "Spine2",
    "Spine1",
    "Hips",
    "LeftArm",
    "RightArm",
    "LeftForeArm",
    "RightForeArm",
    "LeftHand",
    "RightHand",
    "LeftLeg",
    "RightLeg",
    "LeftShin",
    "RightShin",
)

# Case-insensitive filename stem pairing rules: (group_name, attacker_re, defender_re)
_SUFFIX_PAIR_PATTERNS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "atk_def",
        re.compile(r"^(.+?)[_\-\s](?:atk|attack)$", re.IGNORECASE),
        re.compile(r"^(.+?)[_\-\s](?:def|defense|defend)$", re.IGNORECASE),
    ),
    (
        "attacker_defender",
        re.compile(r"^(.+?)[_\-\s]attacker$", re.IGNORECASE),
        re.compile(r"^(.+?)[_\-\s]defender$", re.IGNORECASE),
    ),
    (
        "hit_victim",
        re.compile(r"^(.+?)[_\-\s]hit$", re.IGNORECASE),
        re.compile(r"^(.+?)[_\-\s]victim$", re.IGNORECASE),
    ),
    (
        "p1_p2",
        re.compile(r"^(.+?)[_\-\s]p1$", re.IGNORECASE),
        re.compile(r"^(.+?)[_\-\s]p2$", re.IGNORECASE),
    ),
    (
        "a_b",
        re.compile(r"^(.+?)[_\-\s]a$", re.IGNORECASE),
        re.compile(r"^(.+?)[_\-\s]b$", re.IGNORECASE),
    ),
    (
        "prefix_atk_def",
        re.compile(r"^(?:atk|attacker)[_\-\s](.+)$", re.IGNORECASE),
        re.compile(r"^(?:def|defender)[_\-\s](.+)$", re.IGNORECASE),
    ),
)

_GRAPPLE_HINTS = frozenset({"grapple", "throw", "takedown", "slam", "choke", "grab", "wrestle", "clinch"})
_DEFENDER_NAME_HINTS = re.compile(
    r"(?:^|[_\-\s])(def|defender|victim|target|p2)(?:$|[_\-\s])", re.IGNORECASE
)
_ATTACKER_NAME_HINTS = re.compile(
    r"(?:^|[_\-\s])(atk|attacker|striker|p1)(?:$|[_\-\s])", re.IGNORECASE
)


def _wrap_deg(angle_deg: float) -> float:
    return ((angle_deg + 180.0) % 360.0) - 180.0


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return cleaned[:64] or "pair"


def _compute_relative_spawn(
    tf_a: Mapping[str, Any] | None,
    tf_b: Mapping[str, Any] | None,
) -> tuple[float, float, float]:
    """Express defender ``tf_b`` relative to attacker ``tf_a`` frame-0 heading (+Z forward)."""
    if not isinstance(tf_a, Mapping) or not isinstance(tf_b, Mapping):
        return _DEFAULT_REL_DX, _DEFAULT_REL_DZ, _DEFAULT_REL_DYAW_DEG

    ax = float(tf_a.get("dx", 0.0))
    az = float(tf_a.get("dz", 0.0))
    ayaw = float(tf_a.get("dyaw_deg", tf_a.get("dyaw", 0.0)))

    bx = float(tf_b.get("dx", 0.0))
    bz = float(tf_b.get("dz", 0.0))
    byaw = float(tf_b.get("dyaw_deg", tf_b.get("dyaw", 0.0)))

    vx = bx - ax
    vz = bz - az
    theta = math.radians(-ayaw)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    # Right-handed Y-up rotation around +Y by theta
    rel_dx = vx * cos_t + vz * sin_t
    rel_dz = -vx * sin_t + vz * cos_t
    rel_dyaw = _wrap_deg(byaw - ayaw)
    return round(rel_dx, 5), round(rel_dz, 5), round(rel_dyaw, 3)


def _find_best_contact(
    clip_a: MotionClip | None,
    clip_b: MotionClip | None,
    rel_dx: float,
    rel_dz: float,
    rel_dyaw_deg: float,
) -> tuple[int, str, str, float]:
    """Scan overlapping frames to find minimum attacker effector -> defender body distance."""
    if clip_a is None or clip_b is None:
        return 0, "RightHand", "Chest", round(math.hypot(rel_dx, rel_dz), 4)
    t_len = min(clip_a.num_frames, clip_b.num_frames)
    if t_len <= 0:
        return 0, "RightHand", "Chest", round(math.hypot(rel_dx, rel_dz), 4)

    wp_a, _ = forward_kinematics(clip_a.root_pos[:t_len], clip_a.local_rot_xyzw[:t_len])
    wp_b, _ = forward_kinematics(clip_b.root_pos[:t_len], clip_b.local_rot_xyzw[:t_len])

    a_indices = [VREF22_INDEX[b] for b in _ATTACKER_EFFECTORS]
    b_indices = [VREF22_INDEX[b] for b in _DEFENDER_TARGETS]

    pts_a = wp_a[:, a_indices, :].astype(np.float64)  # (T, Na, 3)
    pts_b_local = wp_b[:, b_indices, :].astype(np.float64)  # (T, Nb, 3)

    # Rotate defender points around +Y by rel_dyaw_deg and translate by (rel_dx, 0, rel_dz)
    theta = math.radians(rel_dyaw_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    bx = pts_b_local[..., 0] * cos_t + pts_b_local[..., 2] * sin_t + rel_dx
    by = pts_b_local[..., 1]
    bz = -pts_b_local[..., 0] * sin_t + pts_b_local[..., 2] * cos_t + rel_dz
    pts_b = np.stack((bx, by, bz), axis=-1)

    diff = pts_a[:, :, np.newaxis, :] - pts_b[:, np.newaxis, :, :]  # (T, Na, Nb, 3)
    dists = np.linalg.norm(diff, axis=-1)  # (T, Na, Nb)
    flat_idx = int(np.argmin(dists))
    t_best, ia_best, ib_best = np.unravel_index(flat_idx, dists.shape)
    min_dist = float(dists[t_best, ia_best, ib_best])
    return (
        int(t_best),
        _ATTACKER_EFFECTORS[int(ia_best)],
        _DEFENDER_TARGETS[int(ib_best)],
        round(min_dist, 4),
    )


def _infer_pair_category(atk: ClipRecord, dfn: ClipRecord) -> str:
    if atk.category in ("combat_grapple", "paired_grapple") or dfn.category in (
        "combat_grapple",
        "paired_grapple",
    ):
        return "paired_grapple"
    all_tags = {t.lower() for t in (*atk.tags, *dfn.tags)}
    if all_tags & _GRAPPLE_HINTS:
        return "paired_grapple"
    return "paired_strike"


def _make_unique_pair_id(base: str, used: set[str]) -> str:
    candidate = f"pair_{_slugify(base)}"
    if candidate not in used:
        used.add(candidate)
        return candidate
    suffix = 2
    while f"{candidate}_{suffix}" in used:
        suffix += 1
    out = f"{candidate}_{suffix}"
    used.add(out)
    return out


def _build_pair_record(
    *,
    pair_id: str,
    atk: ClipRecord,
    dfn: ClipRecord,
    clips_by_id: Mapping[str, MotionClip],
    rel_dx: float,
    rel_dz: float,
    rel_dyaw_deg: float,
    source: str,
    overrides: Mapping[str, Any] | None = None,
) -> ClipPairRecord:
    ov = overrides or {}
    hit_frame, bone_a, bone_b, min_dist = _find_best_contact(
        clips_by_id.get(atk.clip_id),
        clips_by_id.get(dfn.clip_id),
        rel_dx,
        rel_dz,
        rel_dyaw_deg,
    )
    if "hit_frame" in ov and ov["hit_frame"] is not None:
        hit_frame = int(ov["hit_frame"])
    if ov.get("bone_a"):
        bone_a = str(ov["bone_a"])
    if ov.get("bone_b"):
        bone_b = str(ov["bone_b"])
    if "min_dist_m" in ov and ov["min_dist_m"] is not None:
        min_dist = float(ov["min_dist_m"])

    category = str(ov.get("category") or _infer_pair_category(atk, dfn))
    title = str(ov.get("title") or f"{atk.title} vs {dfn.title}")
    summary_en = str(ov.get("summary_en") or f"Paired interaction: {atk.title} against {dfn.title}.")
    summary_zh = str(ov.get("summary_zh") or f"双人配对动作：{atk.title} 对抗 {dfn.title}。")
    merged_tags: list[str] = []
    seen_tags: set[str] = set()
    tag_source: Sequence[str] = ov.get("tags") if isinstance(ov.get("tags"), list) else (*atk.tags, *dfn.tags)
    for t in (*tag_source, "paired", "双人", "配对"):
        ts = str(t).strip()
        low = ts.lower()
        if ts and low not in seen_tags:
            seen_tags.add(low)
            merged_tags.append(ts)

    return ClipPairRecord(
        pair_id=pair_id,
        attacker_clip_id=atk.clip_id,
        defender_clip_id=dfn.clip_id,
        rel_dx=float(rel_dx),
        rel_dz=float(rel_dz),
        rel_dyaw_deg=float(rel_dyaw_deg),
        hit_frame=int(hit_frame),
        bone_a=bone_a,
        bone_b=bone_b,
        min_dist_m=float(min_dist),
        category=category,
        title=title,
        summary_en=summary_en,
        summary_zh=summary_zh,
        tags=merged_tags,
        source=source,
    )


def _match_record_ref(ref: str, records: Sequence[ClipRecord]) -> ClipRecord | None:
    target = ref.strip()
    if not target:
        return None
    low = target.lower()
    for rec in records:
        if rec.clip_id == target:
            return rec
    for rec in records:
        src = rec.source_file
        rel_path = str(rec.metadata.get("rel_file", ""))
        if src.lower() == low or rel_path.lower() == low or Path(src).name.lower() == low:
            return rec
    for rec in records:
        if Path(rec.source_file).stem.lower() == low:
            return rec
    return None


def _parse_pairs_yaml(pairs_yaml: Path) -> list[dict[str, Any]]:
    raw = yaml.safe_load(pairs_yaml.read_text(encoding="utf-8"))
    if raw is None:
        return []
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, Mapping)]
    if isinstance(raw, Mapping) and isinstance(raw.get("pairs"), list):
        return [dict(item) for item in raw["pairs"] if isinstance(item, Mapping)]
    raise ValueError(f"Unsupported pairs.yaml schema in {pairs_yaml}")


def _extract_stem_role(stem: str) -> tuple[str, str, str] | None:
    """Return ``(rule_name, normalized_base_key, role)`` where role is ``'atk'`` or ``'def'``."""
    for rule_name, atk_re, def_re in _SUFFIX_PAIR_PATTERNS:
        m_atk = atk_re.match(stem)
        if m_atk:
            base = re.sub(r"[_\-\s]+", "_", m_atk.group(1).strip().lower())
            if base:
                return rule_name, base, "atk"
        m_def = def_re.match(stem)
        if m_def:
            base = re.sub(r"[_\-\s]+", "_", m_def.group(1).strip().lower())
            if base:
                return rule_name, base, "def"
    return None


def detect_pairs(
    records: list[ClipRecord],
    clips_by_id: dict[str, MotionClip],
    pairs_yaml: Path | None = None,
    *,
    allow_auto: bool = True,
) -> list[ClipPairRecord]:
    """Detect dual-actor paired clips via manual manifest, multi-armature files, and filename rules.

    Strategies execute in strict precedence order:
    1. Manual ``pairs.yaml`` manifest overrides (``source="manual"``).
    2. Multi-armature single-file auto-pairing (same ``source_file`` + ``action_name``,
       ``armature_index`` 0 & 1, preserving stored relative world spawn ``(dx, dz, dyaw)``).
    3. Case-insensitive filename regex pairing (``*_atk/*_def``, ``*_attacker/*_defender``,
       ``*_hit/*_victim``, ``*_p1/*_p2``, ``*_a/*_b``).
    """
    pairs: list[ClipPairRecord] = []
    used_pair_ids: set[str] = set()
    paired_unordered: set[frozenset[str]] = set()

    def _register(pair: ClipPairRecord) -> None:
        key = frozenset((pair.attacker_clip_id, pair.defender_clip_id))
        if key in paired_unordered or pair.attacker_clip_id == pair.defender_clip_id:
            return
        paired_unordered.add(key)
        pairs.append(pair)

    # Strategy 1: Manual pairs.yaml overrides
    if pairs_yaml is not None and Path(pairs_yaml).is_file():
        for idx, entry in enumerate(_parse_pairs_yaml(Path(pairs_yaml))):
            atk_ref = str(entry.get("attacker_clip_id") or entry.get("attacker") or "")
            dfn_ref = str(entry.get("defender_clip_id") or entry.get("defender") or "")
            atk = _match_record_ref(atk_ref, records)
            dfn = _match_record_ref(dfn_ref, records)
            if atk is None or dfn is None or atk.clip_id == dfn.clip_id:
                continue
            rel_dx = float(entry.get("rel_dx", _DEFAULT_REL_DX))
            rel_dz = float(entry.get("rel_dz", _DEFAULT_REL_DZ))
            rel_dyaw = float(entry.get("rel_dyaw_deg", entry.get("rel_dyaw", _DEFAULT_REL_DYAW_DEG)))
            if entry.get("pair_id"):
                pid = str(entry["pair_id"])
                used_pair_ids.add(pid)
            else:
                pid = _make_unique_pair_id(f"manual_{idx}_{atk.clip_id}", used_pair_ids)
            _register(
                _build_pair_record(
                    pair_id=pid,
                    atk=atk,
                    dfn=dfn,
                    clips_by_id=clips_by_id,
                    rel_dx=rel_dx,
                    rel_dz=rel_dz,
                    rel_dyaw_deg=rel_dyaw,
                    source="manual",
                    overrides=entry,
                )
            )

    if not allow_auto:
        return pairs

    # Strategy 2: Multi-armature single-file auto-pairing (same source_file + action_name)
    multi_groups: dict[tuple[str, str], list[tuple[int, ClipRecord]]] = defaultdict(list)
    for rec in records:
        src_key = str(rec.metadata.get("source_path") or rec.source_file or "").strip()
        if not src_key:
            continue
        act_name = str(rec.metadata.get("action_name") or "").strip()
        arm_idx = int(rec.metadata.get("armature_index", 0))
        multi_groups[(src_key, act_name)].append((arm_idx, rec))

    for (src_key, act_name), items in sorted(multi_groups.items()):
        if len(items) < 2:
            continue
        # Deduplicate by armature_index sorted ascending
        by_arm: dict[int, ClipRecord] = {}
        for arm_idx, rec in sorted(items, key=lambda kv: (kv[0], kv[1].clip_id)):
            by_arm.setdefault(arm_idx, rec)
        ordered = [by_arm[k] for k in sorted(by_arm)]
        for i in range(0, len(ordered) - 1, 2):
            rec_a, rec_b = ordered[i], ordered[i + 1]
            # Respect explicit defender/attacker armature naming when present
            name_a = str(rec_a.metadata.get("armature_name", ""))
            name_b = str(rec_b.metadata.get("armature_name", ""))
            if _DEFENDER_NAME_HINTS.search(name_a) and _ATTACKER_NAME_HINTS.search(name_b):
                rec_a, rec_b = rec_b, rec_a
            key = frozenset((rec_a.clip_id, rec_b.clip_id))
            if key in paired_unordered:
                continue
            rel_dx, rel_dz, rel_dyaw = _compute_relative_spawn(
                rec_a.metadata.get("initial_transform"),
                rec_b.metadata.get("initial_transform"),
            )
            stem = Path(src_key).stem
            pid_base = f"{stem}_{act_name}" if act_name and act_name != stem else stem
            pid = _make_unique_pair_id(pid_base, used_pair_ids)
            _register(
                _build_pair_record(
                    pair_id=pid,
                    atk=rec_a,
                    dfn=rec_b,
                    clips_by_id=clips_by_id,
                    rel_dx=rel_dx,
                    rel_dz=rel_dz,
                    rel_dyaw_deg=rel_dyaw,
                    source="multi_armature",
                )
            )

    # Strategy 3: Filename regex pairing
    # Group by (rel_dir, rule_name, base_key, action_name_if_distinct)
    file_buckets: dict[tuple[str, str, str, str], dict[str, list[ClipRecord]]] = defaultdict(
        lambda: {"atk": [], "def": []}
    )
    for rec in records:
        src_name = Path(rec.source_file).name if rec.source_file else rec.clip_id
        stem = Path(src_name).stem
        parsed = _extract_stem_role(stem)
        if parsed is None:
            continue
        rule_name, base_key, role = parsed
        rel_dir = str(rec.metadata.get("rel_dir", "")).strip().lower()
        act = str(rec.metadata.get("action_name", "")).strip()
        # Treat default action matching filename stem as empty so separate files match cleanly
        act_scope = "" if not act or act.lower() in (stem.lower(), "default") else act.lower()
        file_buckets[(rel_dir, rule_name, base_key, act_scope)][role].append(rec)

    for (_, _, base_key, act_scope), bucket in sorted(file_buckets.items()):
        atks = sorted(bucket["atk"], key=lambda r: r.clip_id)
        dfns = sorted(bucket["def"], key=lambda r: r.clip_id)
        for atk, dfn in zip(atks, dfns, strict=False):
            key = frozenset((atk.clip_id, dfn.clip_id))
            if key in paired_unordered:
                continue
            pid_base = f"{base_key}_{act_scope}" if act_scope else base_key
            pid = _make_unique_pair_id(pid_base, used_pair_ids)
            _register(
                _build_pair_record(
                    pair_id=pid,
                    atk=atk,
                    dfn=dfn,
                    clips_by_id=clips_by_id,
                    rel_dx=_DEFAULT_REL_DX,
                    rel_dz=_DEFAULT_REL_DZ,
                    rel_dyaw_deg=_DEFAULT_REL_DYAW_DEG,
                    source="filename",
                )
            )

    return pairs
